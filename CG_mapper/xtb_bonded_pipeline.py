"""
xtb_bonded_pipeline.py
─────────────────────────────────────────────────────────────────────────
Core of run_xtb_bonded.py (embedded there). Derives PER-INTERACTION Kb/Ka
via xTB/GFN-FF (following Martini_Mapper Sec. 2.5), using the CG-Mapper
engine registered as the module "cg_mapper_engine" (extended or reduced
functional-group dictionary, chosen by run_xtb_bonded.py). It only imports
the engine's public mapping/typing functions; all the bond/angle writing
logic with xTB lives in this file.

Embedded modules used (registered in memory by run_xtb_bonded.py):
    cg_mapper_engine        (CG-Mapper engine: extended or reduced dictionary)
    xtb_bonded_params       (xTB sampling and statistical inversion)

Requires the `xtb` binary in the PATH (apt install xtb / module load xtb).

Usage:
    python3 run_xtb_bonded.py "SMILES_or_file" --mol_name TWEEN80 --nconfs 20

Output: a complete .itp (atoms+bonds+angles, with per-interaction Kb/Ka)
at <mol_name>_xtb.itp, ready for NAMD3.
"""

import argparse
import random
import sys

import numpy as np

import cg_mapper_engine as cg
from xtb_bonded_params import (get_xtb_bonded_params, check_xtb_available,
                                sweep_equilibration_ps, diagnose_ester_rotamer,
                                run_xtb_gfnff_ensemble, find_interbead_dihedral)
from rdkit import Chem
from rdkit.Chem import AllChem


def parse_atoms_from_itp(itp_path):
    """
    Reads the [atoms] section of an ALREADY GENERATED .itp (for example,
    one you ran previously with cg_mapper.py and fixed by hand), and
    returns (bead_types, charges, all_smi) in the same order/index they
    appear there — without calling get_types() at all.

    Expected line format (same as write_atoms writes):
        idx  TYPE  resnr  resname  atomname  cgnr  charge  mass  ;smi
    """
    bead_types, charges, all_smi = [], [], []
    in_atoms = False
    with open(itp_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                if in_atoms and bead_types:
                    break  # [atoms] section ended
                continue
            if line.startswith('['):
                in_atoms = (line.lower().startswith('[atoms]'))
                continue
            if line.startswith(';') or line.startswith('#'):
                continue
            if not in_atoms:
                continue
            comment = ''
            if ';' in line:
                line, comment = line.split(';', 1)
            parts = line.split()
            if len(parts) < 7:
                continue
            bead_types.append(parts[1])
            charges.append(float(parts[6]))
            all_smi.append(comment.strip() or '?')
    if not bead_types:
        raise ValueError(
            f"No valid [atoms] section found in {itp_path}")
    return bead_types, charges, all_smi


def embed_single_conformer(mol, seed):
    """
    Generates a SINGLE deterministic 3D conformer (ETKDGv3 + UFF), exactly
    as specified by Martini_Mapper Sec. 2.5: "a three-dimensional structure
    is generated using RDKit with ETKDG embedding, followed by Universal
    Force Field optimization" — a single starting structure, NOT an
    averaged ensemble. The real ensemble is provided by the subsequent xTB
    MD sampling, not RDKit. That's why this is fully decoupled from
    --nconfs: asking cg_mapper.py normally for 20 or 50 conformers should
    have no effect whatsoever on the xTB result.
    """
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 0
    cid = AllChem.EmbedMolecule(mol_h, params)
    if cid < 0:
        # Fallback if the standard deterministic embedding fails
        params.useRandomCoords = True
        params.ignoreSmoothingFailures = True
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid < 0:
            raise RuntimeError(
                "Could not generate an initial 3D conformer (RDKit "
                "ETKDGv3) for this molecule.")
    AllChem.UFFOptimizeMolecule(mol_h, confId=cid)
    return mol_h


# ─────────────────────────────────────────────────────────────────
#  Bond/angle list helpers (same logic that cg_mapper.py uses
#  internally in write_bonds/write_angles, but factored out here
#  so they can be called BEFORE writing the .itp)
# ─────────────────────────────────────────────────────────────────

def compute_bond_list(A_cg, ring_atoms):
    all_bonds = [list(pair) for pair in np.argwhere(A_cg) if pair[1] > pair[0]]
    constraints = []
    for bond in all_bonds:
        share_ring = any(bond[0] in ring and bond[1] in ring
                         for ring in ring_atoms)
        if share_ring:
            constraints.append(bond)
    return all_bonds, constraints


def compute_angle_list(bonds, constraints):
    angles = []
    for bi in range(len(bonds) - 1):
        for bj in range(bi + 1, len(bonds)):
            shared = np.intersect1d(bonds[bi], bonds[bj])
            if np.size(shared) == 1:
                if bonds[bi] not in constraints or bonds[bj] not in constraints:
                    shared_val = int(shared[0])
                    x = next(i for i in bonds[bi] if i != shared_val)
                    z = next(i for i in bonds[bj] if i != shared_val)
                    angles.append([x, shared_val, z])
    return angles


# ─────────────────────────────────────────────────────────────────
#  Writing [bonds] / [angles] using per-interaction Kb/Ka
# ─────────────────────────────────────────────────────────────────

def write_bonds_xtb(itp, A_cg, ring_atoms, real, virtual, mol, beads,
                     nconfs, bond_xtb_params, coords0):
    dihedrals = []
    for r, ring in enumerate(ring_atoms):
        A_cg, dihedrals = cg.ring_bonding(real[r], virtual, A_cg, dihedrals, coords0)
    itp.write('\n[bonds]\n')
    bonds = [list(pair) for pair in np.argwhere(A_cg) if pair[1] > pair[0]]
    denom = max(mol.GetNumConformers(), 1)
    rs = np.zeros(len(bonds))
    coords = np.zeros((len(beads), 3))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = cg.bead_coords(bead, conf, mol)
        for b, bond in enumerate(bonds):
            rs[b] += np.linalg.norm(
                coords[bond[0]] - coords[bond[1]]) / denom
    constraints, con_rs = [], []
    for bond, r in zip(bonds, rs):
        share_ring = any(bond[0] in ring and bond[1] in ring
                         for ring in ring_atoms)
        if share_ring:
            constraints.append(bond)
            con_rs.append(r)
        else:
            key = (bond[0], bond[1])
            if key in bond_xtb_params:
                r_use, k_use = bond_xtb_params[key]
            else:
                r_use, k_use = r, cg.MARTINI_BOND_K
            itp.write('{:5d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
                bond[0]+1, bond[1]+1, 1, r_use, k_use))
    if constraints:
        itp.write('\n#ifdef min\n')
        for con, r in zip(constraints, con_rs):
            itp.write('{:5d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
                con[0]+1, con[1]+1, 1, r, cg.MARTINI_BOND_K_MIN))
        itp.write('\n#else\n')
        itp.write('[constraints]\n')
        for con, r in zip(constraints, con_rs):
            itp.write('{:5d}{:4d}{:5d}{:10.3f}\n'.format(
                con[0]+1, con[1]+1, 1, r))
        itp.write('#endif\n')
    return bonds, constraints, dihedrals


def write_angles_xtb(itp, bonds, constraints, mol, beads, nconfs,
                      angle_xtb_params):
    angles = compute_angle_list(bonds, constraints)
    if not angles:
        return
    itp.write('\n[angles]\n')
    denom = max(mol.GetNumConformers(), 1)
    coords = np.zeros((len(beads), 3))
    thetas = np.zeros(len(angles))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = cg.bead_coords(bead, conf, mol)
        for a, angle in enumerate(angles):
            v1 = coords[angle[0]] - coords[angle[1]]
            v1 /= np.linalg.norm(v1)
            v2 = coords[angle[2]] - coords[angle[1]]
            v2 /= np.linalg.norm(v2)
            thetas[a] += np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
    thetas = thetas * 180.0 / (np.pi * denom)
    for a, t in zip(angles, thetas):
        key = (a[0], a[1], a[2])
        if key in angle_xtb_params:
            t_use, k_use = angle_xtb_params[key]
        else:
            t_use, k_use = t, cg.MARTINI_ANGLE_K
        itp.write('{:5d}{:4d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
            a[0]+1, a[1]+1, a[2]+1, 2, t_use, k_use))


def write_dihedrals_xtb(itp, dihedrals, mol, beads, dihedral_xtb_params):
    """
    Analogous to write_angles_xtb but for ring dihedrals (see
    cg.write_dihedrals for the 100% RDKit-conformer version). If a
    dihedral has parameters derived from xTB (dihedral_xtb_params, see
    xtb_bonded_params.derive_dihedral_params_xtb), those are used
    (theta0/Kd from the real MD trajectory); if not (e.g. because
    --n_replicas>0 wasn't requested or the dihedral wasn't in the list
    passed to get_xtb_bonded_params), it falls back to the geometric
    average over `mol`'s conformers -- same as the previous code did.

    Before this, this function did NOT exist: write_itp_xtb called
    cg.write_dihedrals(itp, dihedrals, mol, beads) directly, which
    averages over mol.GetConformers() -- and since here `mol` is
    `mol_conf` with only ONE conformer (from embed_single_conformer),
    the value written had nothing to do with the average over ~nconfs
    conformers that cg_mapper.py computes for the SAME molecule. With
    dihedral_xtb_params, that single-conformer average is no longer
    needed: the value comes directly from the real xTB trajectory.
    """
    if not dihedrals:
        return
    itp.write('\n[dihedrals]\n')
    denom = max(mol.GetNumConformers(), 1)
    coords = np.zeros((len(beads), 3))
    avg_angles = np.zeros(len(dihedrals))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = cg.bead_coords(bead, conf, mol)
        for d, dih in enumerate(dihedrals):
            v1 = coords[dih[1]] - coords[dih[0]]
            v2 = coords[dih[2]] - coords[dih[1]]
            v3 = coords[dih[3]] - coords[dih[2]]
            n1 = np.cross(v1, v2)
            n2 = np.cross(v2, v3)
            n1_norm = np.linalg.norm(n1)
            n2_norm = np.linalg.norm(n2)
            if n1_norm < 1e-10 or n2_norm < 1e-10:
                continue
            n1 /= n1_norm
            n2 /= n2_norm
            avg_angles[d] += np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))
    avg_angles = avg_angles * 180.0 / (np.pi * denom)

    for dih, angle in zip(dihedrals, avg_angles):
        key = tuple(dih)
        if key in dihedral_xtb_params:
            angle_use, k_use = dihedral_xtb_params[key]
        else:
            angle_use, k_use = angle, cg.MARTINI_DIHEDRAL_K
        itp.write('{:5d}{:4d}{:4d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
            dih[0]+1, dih[1]+1, dih[2]+1, dih[3]+1, 2, angle_use, k_use))


def _build_bond_angle_lists_for_xtb(coords0, A_cg, ring_beads):
    """
    Pre-pass: extends A_cg via ring_bonding (idempotent) to get the
    final list of bonds/angles/dihedrals BEFORE running xTB. Factored
    out so it can be reused both when writing the final .itp
    (`write_itp_xtb`) and in the equilibration_ps sweep mode
    (`--equilibration_sweep`).

    Returns: (real_bond_pairs, angle_list, dihedral_list) — lists of
    bead-index tuples (real bonds, without constraints; angles with the
    vertex in the middle; ring dihedrals as produced by cg.ring_bonding).
    """
    real_beads_tmp, virtual_beads_tmp = [], {}
    for ring in ring_beads:
        rs, vs = cg.get_virtual_sites(ring, coords0, A_cg)
        virtual_beads_tmp.update(vs)
        real_beads_tmp.append(rs)
    dihedral_list = []
    for r, ring in enumerate(ring_beads):
        A_cg, dihedral_list = cg.ring_bonding(
            real_beads_tmp[r], virtual_beads_tmp, A_cg, dihedral_list,
            coords0)

    all_bonds, constraints = compute_bond_list(A_cg, ring_beads)
    real_bond_pairs = [b for b in all_bonds if b not in constraints]
    angle_list = compute_angle_list(all_bonds, constraints)
    return real_bond_pairs, angle_list, dihedral_list



def write_itp_xtb(mol_name, bead_types, coords0, charges, all_smi,
                   A_cg, itp_name, ring_beads, beads, mol, nconfs,
                   xtb_temp, xtb_time_ps, xtb_timestep_fs, xtb_dump_fs,
                   n_replicas=3, omp_threads_per_replica=1, outlier_z=2.0,
                   equilibration_ps=2.0, auto_diagnose_rotamers=True):
    real_bond_pairs, angle_list, dihedral_list = _build_bond_angle_lists_for_xtb(
        coords0, A_cg, ring_beads)

    print(f"      Running xTB/GFN-FF ({n_replicas} replica(s), IN "
          f"PARALLEL): {len(real_bond_pairs)} bonds, "
          f"{len(angle_list)} angles, {len(dihedral_list)} dihedrals "
          f"to derive…")
    bond_xtb_params, angle_xtb_params, dihedral_xtb_params = get_xtb_bonded_params(
        mol, beads,
        bonds=[(b[0], b[1]) for b in real_bond_pairs],
        angles=[(a[0], a[1], a[2]) for a in angle_list],
        dihedrals=[tuple(d) for d in dihedral_list],
        conf_id=0, temp=xtb_temp,
        total_time_ps=xtb_time_ps,
        timestep_fs=xtb_timestep_fs,
        dump_fs=xtb_dump_fs,
        n_replicas=n_replicas,
        omp_threads_per_replica=omp_threads_per_replica,
        outlier_z=outlier_z,
        equilibration_ps=equilibration_ps,
        auto_diagnose_rotamers=auto_diagnose_rotamers,
    )

    with open(itp_name, 'w') as itp:
        itp.write('[moleculetype]\n')
        itp.write(f'{mol_name}    2\n')
        virtual, real = cg.write_atoms(
            itp, A_cg, mol_name, bead_types, charges, all_smi,
            coords0, ring_beads, beads)
        bonds, constraints, dihedrals = write_bonds_xtb(
            itp, A_cg, ring_beads, real, virtual, mol, beads, nconfs,
            bond_xtb_params, coords0)
        write_angles_xtb(itp, bonds, constraints, mol, beads, nconfs,
                          angle_xtb_params)
        if dihedrals:
            write_dihedrals_xtb(itp, dihedrals, mol, beads,
                                 dihedral_xtb_params)
        if virtual:
            cg.write_virtual_sites(itp, virtual, beads)


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Derives per-interaction Kb/Ka via xTB/GFN-FF "
                     "(Martini_Mapper Sec. 2.5), reusing cg_mapper.py "
                     "without modifying it.")
    parser.add_argument('input', help='SMILES or file (.sdf/.mol/.mol2/.pdb)')
    parser.add_argument('--mol_name', default='MOL')
    parser.add_argument('--nconfs', type=int, default=20,
        help=('IGNORED by the xTB pipeline (kept only for signature '
              'compatibility with cg_mapper.py). The 3D starting point '
              'for xTB is controlled with --seed, not this.'))
    parser.add_argument('--n_iter', type=int, default=3)
    parser.add_argument('--max_topology_size', type=int, default=3)
    parser.add_argument('--no_http', action='store_true')
    parser.add_argument('--xtb_temp', type=float, default=300.0)
    parser.add_argument('--xtb_time_ps', type=float, default=30.0,
        help=('Total MD time per replica, in ps (default: 30, previously '
              '10). More time -> more robust fluctuation statistics for '
              'deriving Kb/Ka.'))
    parser.add_argument('--xtb_timestep_fs', type=float, default=0.1)
    parser.add_argument('--xtb_dump_fs', type=float, default=100.0,
        help=('How often (in fs) a trajectory frame is saved '
              '(default: 100, previously 10). With a 0.1 fs integration '
              'step, dumping every 10 fs saves frames separated by only '
              '100 dynamics steps -highly correlated and with no new '
              'statistical info-. Raising this to 100-500 fs speeds up '
              'the calculation (less disk I/O) and gives frames closer '
              'to independent.'))
    parser.add_argument('--n_replicas', type=int, default=3,
        help=('Number of independent xTB MD replicas to combine to '
              'compute Kb/Ka (default: 3). They are LAUNCHED IN '
              'PARALLEL (subprocess.Popen, non-blocking) instead of '
              'running one after another, so wall-clock time is ~that '
              'of a single replica. xTB does not allow fixing the '
              'initial-velocity seed, so each replica samples '
              'independently — combining them gives more stable values '
              'that are less dependent on the particular run.'))
    parser.add_argument('--omp_threads_per_replica', type=int, default=1,
        help=('OpenMP threads (OMP_NUM_THREADS) that EACH xTB process '
              'will use (default: 1). Since the replicas run in '
              'parallel, leaving this at 1 avoids them competing for '
              'the same cores. Only raise it if you clearly have more '
              'free cores than n_replicas * omp_threads_per_replica.'))
    parser.add_argument('--outlier_z', type=float, default=2.0,
        help=('Threshold (in standard deviations of each replica\'s own '
              'error) to decide, PER bond/angle, whether the replicas '
              'are consistent with each other (-> combined into a '
              'single ensemble, pool) or whether one drifted to another '
              'conformation (-> the Kb/Ka computed per replica are '
              'averaged instead of mixing the frames). Default: 2.0. '
              'Lower it (e.g. 1.5) to be stricter/more conservative, or '
              'raise it (e.g. 3.0) to trust the pool more.'))
    parser.add_argument('--equilibration_ps', type=float, default=2.0,
        help=('Initial segment (in ps) discarded from EACH replica '
              'before computing Kb/Ka (default: 2.0 ps). Prevents the '
              'thermal "settling" transient -different and random in '
              'each replica/run- from erratically inflating or '
              'deflating the variance (and therefore Kb/Ka), even if '
              'r0/theta0 look stable. Raise it if Kb/Ka keep varying a '
              'lot between runs; set it to 0.0 to disable.'))
    parser.add_argument('--equilibration_sweep', type=str, default=None,
        help=('If passed (e.g. "0,1,2,3,5,8,10"), instead of writing '
              'the .itp it runs the xTB MD ONCE and tries that list of '
              'equilibration_ps values (in ps, comma-separated) over '
              'the same frames -without relaunching xTB-, printing a '
              'table of r0/Kb and theta0/Ka per candidate so you can '
              'choose the correct equilibration_ps with evidence. Ends '
              'there, does not generate the final .itp.'))
    parser.add_argument('--diagnose_ester_rotamer', action='store_true',
        help=('Diagnoses whether the replicas got trapped in different '
              'rotamers of the O=C-O-C dihedral of an ester group '
              '(common in unstable Kb/Ka that never converge even if '
              'you raise total_time_ps). Runs the xTB MD ONCE, groups '
              'the dihedral from all replicas into 2 populations '
              '(circular clustering) and shows what fraction of each '
              'replica falls into each one. Can be combined with '
              '--equilibration_sweep (they share the same xTB run). '
              'Does not generate the final .itp.'))
    parser.add_argument('--diagnose_bead_bond', type=str, default=None,
        metavar='BEAD_I,BEAD_J',
        help=('Diagnoses rotamer trapping in the EXTERNAL dihedral '
              'connecting two neighboring beads (1-indexed bead numbers '
              'as in the .itp, e.g. "3,5" to check the Bond 3-5 link). '
              'Unlike --diagnose_ester_rotamer (which only looks at the '
              'INTERNAL geometry of the ester group), this builds the '
              'dihedral around the actual bond crossing the boundary '
              'between the two beads, using the molecule\'s chemical '
              'connectivity -- useful for checking, e.g., the bond '
              'between the ester and a neighboring glycerol/polar head. '
              'Can be combined with --diagnose_ester_rotamer and/or '
              '--equilibration_sweep (they share the same xTB run). '
              'Does not generate the final .itp. NOTE: normally this '
              'flag isn\'t needed -- the automatic sweep (see '
              '--no_auto_diagnose_rotamers) already checks ALL bonds on '
              'its own, on every normal run.'))
    parser.add_argument('--no_auto_diagnose_rotamers', action='store_true',
        help=('By default, EVERY normal run (the one that generates the '
              '.itp) automatically checks the external dihedral of ALL '
              'bead-bead bonds looking for rotamer trapping (reusing '
              'the same MD frames, no extra xTB cost) and only warns on '
              'screen if it finds something -- no need to request it '
              'manually or repeat the analysis molecule by molecule. '
              'Pass this flag to disable that check (e.g. to save the '
              'extra, cheap, dihedral computation if you want to).'))
    parser.add_argument('--out_itp', default=None)
    parser.add_argument('--from_itp', default=None, metavar='FILE.itp',
        help=('Instead of typing the beads with get_types() (which '
              'requires fragment_DGs.dat and can fail), read the bead '
              'types, charges and comments DIRECTLY from an already '
              'generated .itp (e.g. one you ran previously with '
              'cg_mapper.py and fixed by hand). The number of beads '
              'must match EXACTLY the mapping of this SMILES/parameters, '
              'or the script stops with an error.'))
    parser.add_argument('--seed', type=int, default=42,
        help=('Fixed seed for conformer generation (RDKit). '
              'cg_mapper.py uses a RANDOM seed by default on each run, '
              'which makes the starting conformer -and therefore Kb/Ka- '
              'change every time. Fixing --seed gives reproducible '
              'results between runs (default: 42).'))
    args = parser.parse_args()

    if not check_xtb_available():
        print("ERROR: the 'xtb' binary is not in the PATH.")
        print("Install it with: sudo apt install xtb")
        print("(or load the corresponding module on Leftraru/NLHPC)")
        sys.exit(1)

    out_itp = args.out_itp or f"{args.mol_name}_xtb.itp"

    print(f"\n[1/4] Loading molecule…")
    mol, has_3d = cg.load_molecule(args.input)
    print(f"      {mol.GetNumAtoms()} heavy atoms")

    print(f"[2/4] Spectral CG mapping (n_iter={args.n_iter})…")
    matched_maps, matched_beads_list = cg.get_smarts_matches(mol)
    ring_atoms = cg.get_ring_atoms(mol)
    A_cg, beads, ring_beads = cg.mapping(
        mol, ring_atoms, matched_maps, args.n_iter, args.max_topology_size)
    print(f"      {len(beads)} CG beads generated")
    for i, b in enumerate(beads):
        print(f"        bead {i+1}: atoms {b}")

    print(f"[3/4] Generating single 3D conformer (RDKit ETKDGv3 + UFF, "
          f"seed={args.seed}) — decoupled from --nconfs…")
    mol_conf = embed_single_conformer(mol, args.seed)
    coords0 = cg.get_coords(mol_conf, beads)

    if (args.equilibration_sweep or args.diagnose_ester_rotamer or
            args.diagnose_bead_bond):
        eq_candidates = None
        if args.equilibration_sweep:
            try:
                eq_candidates = [float(x) for x in
                                  args.equilibration_sweep.split(",")]
            except ValueError:
                print(f"\nERROR: --equilibration_sweep must be a list "
                      f"of comma-separated numbers, e.g. "
                      f"'0,1,2,3,5,8'. Received: "
                      f"'{args.equilibration_sweep}'")
                sys.exit(1)

        bead_bond_pair = None
        if args.diagnose_bead_bond:
            try:
                i_str, j_str = args.diagnose_bead_bond.split(",")
                bead_bond_pair = (int(i_str) - 1, int(j_str) - 1)
            except ValueError:
                print(f"\nERROR: --diagnose_bead_bond must be "
                      f"'BEAD_I,BEAD_J' (1-indexed bead numbers, "
                      f"e.g. '3,5'). Received: "
                      f"'{args.diagnose_bead_bond}'")
                sys.exit(1)

        print(f"\n[diagnostic] Running xTB/GFN-FF ONCE "
              f"({args.n_replicas} replica(s)) to share between the "
              f"requested diagnostics…")
        diag_result = run_xtb_gfnff_ensemble(
            mol_conf, conf_id=0, temp=args.xtb_temp,
            total_time_ps=args.xtb_time_ps,
            timestep_fs=args.xtb_timestep_fs,
            dump_fs=args.xtb_dump_fs,
            n_replicas=args.n_replicas,
            omp_threads_per_replica=args.omp_threads_per_replica,
            verbose=True, return_per_replica=True)
        frames_per_replica = diag_result["per_replica"]

        if args.diagnose_ester_rotamer:
            diagnose_ester_rotamer(mol_conf, frames_per_replica, verbose=True)

        if bead_bond_pair is not None:
            bead_i, bead_j = bead_bond_pair
            dihedral_atoms = find_interbead_dihedral(mol_conf, beads,
                                                       bead_i, bead_j)
            if dihedral_atoms is None:
                print(f"\n[diagnose_bead_bond] No direct bond found "
                      f"between bead {bead_i+1} and bead "
                      f"{bead_j+1} -- check that they are real "
                      f"neighbors (e.g. that Bond {bead_i+1}-{bead_j+1} "
                      f"exists in the .itp).")
            else:
                print(f"\n[diagnose_bead_bond] External dihedral bead "
                      f"{bead_i+1}-{bead_j+1}: atoms "
                      f"{[a+1 for a in dihedral_atoms]} (1-indexed)")
                diagnose_ester_rotamer(mol_conf, frames_per_replica,
                                        dihedral_atoms=dihedral_atoms,
                                        verbose=True)

        if eq_candidates is not None:
            real_bond_pairs, angle_list, _dihedral_list = _build_bond_angle_lists_for_xtb(
                coords0, A_cg, ring_beads)
            print(f"\n[equilibration_sweep] Trying equilibration_ps = "
                  f"{eq_candidates} on the same frames: "
                  f"{len(real_bond_pairs)} bonds, "
                  f"{len(angle_list)} angles…")
            sweep_equilibration_ps(
                mol_conf, beads,
                bonds=[(b[0], b[1]) for b in real_bond_pairs],
                angles=[(a[0], a[1], a[2]) for a in angle_list],
                conf_id=0, temp=args.xtb_temp,
                outlier_z=args.outlier_z,
                equilibration_candidates_ps=eq_candidates,
                dump_fs=args.xtb_dump_fs,
                frames_per_replica=frames_per_replica,
            )

        print("\n[diagnostic] Done. The final .itp was not generated -- "
              "run again without these flags with the parameters you "
              "chose based on the above.")
        sys.exit(0)

    print(f"[4/4] Typing beads and running xTB…")
    if args.from_itp:
        print(f"      Reading bead types directly from: {args.from_itp}")
        bead_types, charges, all_smi = parse_atoms_from_itp(args.from_itp)
        if len(bead_types) != len(beads):
            print(f"\nERROR: the .itp '{args.from_itp}' has "
                  f"{len(bead_types)} beads in [atoms], but the mapping "
                  f"of this SMILES with --n_iter {args.n_iter} "
                  f"--max_topology_size {args.max_topology_size} produced "
                  f"{len(beads)} beads. They don't match -- check that "
                  f"you're using the SAME mapping parameters you used to "
                  f"originally generate that .itp.")
            sys.exit(1)
        print(f"      OK: {len(bead_types)} beads match. Types: "
              f"{bead_types}")
    else:
        try:
            bead_types, charges, all_smi = cg.get_types(
                beads, mol, ring_beads, matched_maps, matched_beads_list,
                no_http=args.no_http)
        except Exception as e:
            print(f"      NOTICE: get_types() failed ({e})")
            print(f"      Using PLACEHOLDER bead types ('C1') — this does NOT")
            print(f"      affect the Kb/Ka values derived by xTB,")
            print(f"      only the type column in [atoms]. Fix them by")
            print(f"      hand in the output .itp if you're going to use it as-is.")
            print(f"      (Tip: if you already have an .itp with correct "
                  f"types, use --from_itp that_path.itp instead of this.)")
            bead_types = ['C1'] * len(beads)
            charges = [0.0] * len(beads)
            all_smi = ['?'] * len(beads)

    write_itp_xtb(
        args.mol_name, bead_types, coords0, charges, all_smi,
        A_cg, out_itp, ring_beads, beads, mol_conf, args.nconfs,
        xtb_temp=args.xtb_temp, xtb_time_ps=args.xtb_time_ps,
        xtb_timestep_fs=args.xtb_timestep_fs, xtb_dump_fs=args.xtb_dump_fs,
        n_replicas=args.n_replicas,
        omp_threads_per_replica=args.omp_threads_per_replica,
        outlier_z=args.outlier_z,
        equilibration_ps=args.equilibration_ps,
        auto_diagnose_rotamers=not args.no_auto_diagnose_rotamers,
    )

    print(f"\n{'='*60}")
    print(f"  Done. File generated: {out_itp}")
    print(f"{'='*60}")
    with open(out_itp) as f:
        print(f.read())


if __name__ == '__main__':
    main()
