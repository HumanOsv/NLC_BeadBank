#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gro_itp_to_charmm_v3.py
Converts Martini 2 (GROMACS) .gro and .itp files to:
  - a .pdb file
  - a CHARMM topology (.top)
  - CHARMM parameters (.prm)

GROMACS -> CHARMM/NAMD conversion factors:
  Distances    : nm  * 10         -> Angstrom
  Bonds k      : kJ/mol/nm2 / 836.8  -> kcal/mol/A2   (= 2 * 4.184 * 100)
  Angles k     : kJ/mol / 8.368   -> kcal/mol      (funct=2, Martini cosine)
               : kJ/mol/rad2 / 8.368 -> kcal/mol/rad2 (funct=1, harmonic)
  Dihedrals k  : kJ/mol / 4.184   -> kcal/mol
  Impropers k  : kJ/mol / 4.184   -> kcal/mol      (funct=2 in [dihedrals])

Usage:
    python gro_itp_to_charmm_v3.py molecule.gro molecule.itp [prefix]

Arguments:
    molecule.gro   : GROMACS coordinate file
    molecule.itp   : GROMACS topology/parameter file (Martini 2)
    prefix         : (optional) prefix for output files
                     defaults to the molname from the .itp

Output:
    <prefix>.pdb   : coordinates in PDB format
    <prefix>.top   : CHARMM topology (for NAMD)
    <prefix>_bonds.prm : CHARMM geometric parameters (for NAMD)
    <prefix>_lj.prm   : CHARMM LJ parameters - NONBONDED + NBFIX (for NAMD)

Notes on conditional blocks in the .itp:
    #ifdef min / #else / #endif blocks are common in Martini.
    By default the #else block is used (normal simulation, constraints).
    Pass --use-min to use the #ifdef min block (minimization, rigid bonds).
"""

import sys
import os
import re
import argparse
import random

# ─────────────────────────────────────────
# Conversion factors
# ─────────────────────────────────────────
NM_TO_ANG     = 10.0     # nm -> Angstrom
BOND_K_CONV   = 836.8    # kJ/mol/nm2 -> kcal/mol/A2  (= 2 * 4.184 * 100)
ANGLE_K_CONV  = 8.368    # kJ/mol -> kcal/mol           (= 2 * 4.184)
KCAL_PER_KJ   = 4.184    # base conversion

# Standard atomic masses (u) — used only if the .itp does not provide a mass
MASSES = {
    "C": 12.011, "c": 12.011,
    "H": 1.008,  "h": 1.008,
    "O": 15.999, "o": 15.999,
    "N": 14.007, "n": 14.007,
    "S": 32.06,  "s": 32.06,
    "P": 30.974, "p": 30.974,
    "F": 18.998, "f": 18.998,
    "Cl":35.45,  "cl":35.45,
    "Br":79.904, "br":79.904,
    "I": 126.90, "i": 126.90,
}

# Martini 2 bead masses by type (fallback if no mass is given in column 8)
MARTINI_BEAD_MASS = {
    "C1": 72.0, "C2": 72.0, "C3": 72.0, "C4": 72.0, "C5": 72.0,
    "C6": 72.0,
    "N1": 72.0, "N2": 72.0, "N3": 72.0, "N4": 72.0, "N5": 72.0,
    "N6": 72.0,
    "P1": 72.0, "P2": 72.0, "P3": 72.0, "P4": 72.0, "P5": 72.0,
    "P6": 72.0,
    "Q1": 72.0, "Q2": 72.0, "Q3": 72.0, "Q4": 72.0, "Q5": 72.0,
    "SN0": 45.0, "SN1": 45.0, "SN2": 45.0, "SN3": 45.0, "SN4": 45.0,
    "SC1": 45.0, "SC2": 45.0, "SC3": 45.0, "SC4": 45.0, "SC5": 45.0,
    "SC6": 45.0, "SP1": 45.0, "SP2": 45.0, "SP3": 45.0, "SP4": 45.0,
    "SP5": 45.0,
    "TC1": 36.0, "TC2": 36.0, "TC3": 36.0, "TC4": 36.0, "TC5": 36.0,
    "TP1": 36.0, "TP2": 36.0, "TP3": 36.0, "TP4": 36.0,
    "TN1": 36.0, "TN2": 36.0, "TN3": 36.0, "TN4": 36.0, "TN5": 36.0,
}


def estimate_mass_from_smiles(smiles):
    """Estimates molecular mass by summing C/H/O/N/S/P/halogens from the SMILES."""
    total = 0.0
    i = 0
    while i < len(smiles):
        two = smiles[i:i+2]
        one = smiles[i:i+1]
        if two in MASSES:
            total += MASSES[two]
            i += 2
        elif one in MASSES:
            total += MASSES[one]
            i += 1
        else:
            i += 1
    return total if total > 0 else 72.0  # default Martini bead


def get_bead_mass(btype, itp_mass, smiles):
    """
    Returns the bead mass with the following priority:
      1. Mass from the .itp (column 8) if > 0
      2. MARTINI_BEAD_MASS table by type
      3. Estimate from SMILES
      4. Default 72.0
    """
    if itp_mass > 0:
        return itp_mass
    if btype in MARTINI_BEAD_MASS:
        return MARTINI_BEAD_MASS[btype]
    if smiles:
        return estimate_mass_from_smiles(smiles)
    return 72.0


# ─────────────────────────────────────────
# #ifdef directive preprocessor
# ─────────────────────────────────────────

def preprocess_itp(lines, use_min=False):
    """
    Resolves #ifdef min / #else / #endif blocks in the .itp.

    If use_min=False (default, normal simulation):
        - Discards the block between #ifdef min ... #else
        - Keeps the block between #else ... #endif

    If use_min=True (minimization):
        - Keeps the block between #ifdef min ... #else
        - Discards the block between #else ... #endif

    Also removes other preprocessor directives such as #include, #define, #undef, etc.
    """
    result = []
    # State: None | "ifdef_min" | "else_block"
    state = None

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("#ifdef") and "min" in stripped:
            state = "ifdef_min"
            continue
        if stripped == "#else" and state in ("ifdef_min", "else_block"):
            state = "else_block"
            continue
        if stripped == "#endif" and state in ("ifdef_min", "else_block"):
            state = None
            continue

        # Ignore other preprocessor directives
        if stripped.startswith("#"):
            continue

        if state == "ifdef_min":
            if use_min:
                result.append(line)
            # else: discard
        elif state == "else_block":
            if not use_min:
                result.append(line)
            # else: discard
        else:
            result.append(line)

    return result


# ─────────────────────────────────────────
# Parsers
# ─────────────────────────────────────────

def parse_gro(filename):
    """Parses a .gro file. Returns (title, atoms_list, box_tuple) in nm."""
    atoms = []
    with open(filename, "r") as fh:
        lines = fh.readlines()
    title  = lines[0].strip()
    natoms = int(lines[1].strip())
    for line in lines[2:2+natoms]:
        resnum   = int(line[0:5])
        resname  = line[5:10].strip()
        atomname = line[10:15].strip()
        atomnum  = int(line[15:20])
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        atoms.append({
            "resnum": resnum, "resname": resname,
            "atomname": atomname, "atomnum": atomnum,
            "x": x, "y": y, "z": z
        })
    box_line = lines[2+natoms].split()
    box_vals = list(map(float, box_line))
    # Supports orthogonal box (3 values) or triclinic box (9 values)
    if len(box_vals) >= 3:
        bx, by, bz = box_vals[0], box_vals[1], box_vals[2]
    else:
        bx = by = bz = 5.0
    return title, atoms, (bx, by, bz)


def parse_martini_prm(filename):
    """
    Parses the NONBONDED and NBFIX sections of a Martini .prm file.

    Returns a dict with two keys:
      'nonbonded': {base_type: (mass, epsilon, rmin2)}
        Example: 'P3' -> (0.0, -1.195, 2.35)

      'nbfix': {(type_i, type_j): (epsilon, rmin)}
        Example: ('P5','P3') -> (-1.33843, 5.27557)
        The key is always stored with the pair in the file's original order.

    NONBONDED format:
        type  mass  epsilon  rmin2  ! comment
    NBFIX format:
        type_i  type_j  epsilon  rmin  ! comment
    """
    result = {"nonbonded": {}, "nbfix": {}}
    section = None   # None | "nonbonded" | "nbfix"

    try:
        with open(filename, "r") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped or stripped.startswith("!"):
                    continue

                # Detect section headers
                if re.match(r"^NONBONDED\b", stripped, re.IGNORECASE):
                    section = "nonbonded"
                    continue
                if re.match(r"^NBFIX\b", stripped, re.IGNORECASE):
                    section = "nbfix"
                    continue
                if re.match(r"^END\b", stripped, re.IGNORECASE):
                    section = None
                    continue

                # Detect a new section from a keyword with no leading numbers
                # Only applies in the nonbonded section (in nbfix the 2nd token is
                # another type, not a number)
                if section == "nonbonded" and re.match(r"^[A-Za-z]", stripped):
                    tokens_check = stripped.split()
                    if len(tokens_check) >= 2 and not _is_float(tokens_check[1]):
                        # This is a new header (BONDS, ANGLES, etc.)
                        section = None
                        continue

                # Strip inline comments
                data_part = stripped.split("!")[0].strip()
                tokens = data_part.split()

                if section == "nonbonded" and len(tokens) >= 4:
                    tipo = tokens[0]
                    try:
                        masa    = float(tokens[1])
                        epsilon = float(tokens[2])
                        rmin2   = float(tokens[3])
                        result["nonbonded"][tipo] = (masa, epsilon, rmin2)
                    except ValueError:
                        pass

                elif section == "nbfix" and len(tokens) >= 4:
                    try:
                        ti, tj      = tokens[0], tokens[1]
                        epsilon     = float(tokens[2])
                        rmin        = float(tokens[3])
                        result["nbfix"][(ti, tj)] = (epsilon, rmin)
                        # Also store the reverse order for bidirectional lookup
                        if (tj, ti) not in result["nbfix"]:
                            result["nbfix"][(tj, ti)] = (epsilon, rmin)
                    except ValueError:
                        pass

    except FileNotFoundError:
        print(f"[WARN] Martini .prm file not found: {filename}")
    return result


def _is_float(s):
    """Returns True if s can be converted to float."""
    try:
        float(s)
        return True
    except ValueError:
        return False


def assign_unique_types(atoms):
    """
    Assigns a unique type to each atom: base_type + random 2-digit suffix.
    Guarantees there are no collisions between different atoms.

    Example:
        SN0 -> SN082
        SN0 -> SN015   (different from the previous one)
        P3  -> P347

    Returns dict: {atom_id: unique_type_str}
    """
    used = set()
    result = {}
    for a in atoms:
        base = a["type"]
        # Try until an unused suffix is found
        for _ in range(1000):
            suffix = f"{random.randint(0, 99):02d}"
            candidate = f"{base}{suffix}"
            if candidate not in used:
                used.add(candidate)
                result[a["id"]] = candidate
                break
        else:
            # Extreme fallback: use the atom's id
            candidate = f"{base}{a['id']}"
            used.add(candidate)
            result[a["id"]] = candidate
    return result


def parse_itp(filename, use_min=False):
    """
    Parses a Martini 2 .itp file. Returns a dict with:
      molname, atoms, bonds, constraints, angles, dihedrals, impropers

    Handles:
      - #ifdef min / #else / #endif blocks
      - [constraints] section (fixed distances, no k)
      - [dihedrals] section with funct=2 (Martini improper)
      - SMILES in comments (with or without a space: '; SMILES' or ';SMILES')
      - Bead mass from column 8 of the .itp
    """
    data = {
        "molname": "", "atoms": [],
        "bonds": [], "constraints": [],
        "angles": [], "dihedrals": [], "impropers": [],
        "virtual_sitesn": [], "exclusions": []
    }
    section = None

    with open(filename, "r") as fh:
        raw_lines = fh.readlines()

    # Preprocess directives
    lines = preprocess_itp(raw_lines, use_min=use_min)

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue

        m = re.match(r"\[\s*(\w+)\s*\]", line)
        if m:
            section = m.group(1).lower()
            continue

        if section == "moleculetype":
            parts = line.split()
            if parts:
                data["molname"] = parts[0]

        elif section == "atoms":
            smiles = ""
            main = line
            if ";" in line:
                main, comment = line.split(";", 1)
                # The SMILES may be right after the ; or separated by a space
                ctokens = comment.strip().split()
                if ctokens:
                    smiles = ctokens[0]
            parts = main.split()
            if len(parts) >= 6 and parts[0].isdigit():
                itp_mass = float(parts[7]) if len(parts) > 7 else 0.0
                data["atoms"].append({
                    "id":      int(parts[0]),
                    "type":    parts[1],
                    "resnr":   int(parts[2]),
                    "residue": parts[3],
                    "atom":    parts[4],
                    "cgnr":    int(parts[5]),
                    "charge":  float(parts[6]) if len(parts) > 6 else 0.0,
                    "mass":    itp_mass,
                    "smiles":  smiles,
                    "unique_type": ""   # assigned after all atoms are parsed
                })

        elif section == "bonds":
            parts = line.split(";")[0].split()
            if len(parts) >= 5 and parts[0].isdigit():
                data["bonds"].append({
                    "i": int(parts[0]), "j": int(parts[1]),
                    "funct":      int(parts[2]),
                    "length_nm":  float(parts[3]),
                    "force_kJ":   float(parts[4])
                })
            elif len(parts) == 4 and parts[0].isdigit():
                # bond with no k (rare but possible)
                data["bonds"].append({
                    "i": int(parts[0]), "j": int(parts[1]),
                    "funct":      int(parts[2]),
                    "length_nm":  float(parts[3]),
                    "force_kJ":   0.0
                })

        elif section == "constraints":
            # [constraints]: distance only, no force constant
            parts = line.split(";")[0].split()
            if len(parts) >= 3 and parts[0].isdigit():
                data["constraints"].append({
                    "i": int(parts[0]), "j": int(parts[1]),
                    "funct":     int(parts[2]),
                    "length_nm": float(parts[3]) if len(parts) > 3 else 0.0
                })

        elif section == "angles":
            parts = line.split(";")[0].split()
            if len(parts) >= 6 and parts[0].isdigit():
                data["angles"].append({
                    "i": int(parts[0]), "j": int(parts[1]), "k": int(parts[2]),
                    "funct":     int(parts[3]),
                    "angle_deg": float(parts[4]),
                    "force_kJ":  float(parts[5])
                })

        elif section == "dihedrals":
            parts = line.split(";")[0].split()
            if len(parts) >= 7 and parts[0].isdigit():
                funct = int(parts[4])
                if funct == 2:
                    # Martini improper dihedral (dihedral angle restraint)
                    data["impropers"].append({
                        "i": int(parts[0]), "j": int(parts[1]),
                        "k": int(parts[2]), "l": int(parts[3]),
                        "funct": funct,
                        "phase": float(parts[5]),
                        "kd":    float(parts[6]),
                        "mult":  int(parts[7]) if len(parts) > 7 else 1
                    })
                else:
                    # Proper dihedral (funct=1 periodic, funct=3 Ryckaert-Bellemans)
                    data["dihedrals"].append({
                        "i": int(parts[0]), "j": int(parts[1]),
                        "k": int(parts[2]), "l": int(parts[3]),
                        "funct": funct,
                        "phase": float(parts[5]),
                        "kd":    float(parts[6]),
                        "mult":  int(parts[7]) if len(parts) > 7 else 1
                    })

        elif section == "virtual_sitesn":
            # Format: vs_id  n_constructors  bead1 w1  bead2 w2  ...
            # Example:     5  3    2  0.201    3  0.260    4  0.539
            # vs_id=5, n_constructors=3, beads=[(2,0.201),(3,0.260),(4,0.539)]
            parts = line.split(";")[0].split()
            if len(parts) >= 3 and parts[0].isdigit():
                vs_id        = int(parts[0])
                n_constructors = int(parts[1])
                # The (bead_id, weight) pairs start at parts[2]
                pairs = parts[2:]
                constructors = []
                idx = 0
                while idx + 1 < len(pairs):
                    try:
                        bead_id = int(pairs[idx])
                        weight  = float(pairs[idx + 1])
                        constructors.append((bead_id, weight))
                        idx += 2
                    except ValueError:
                        break
                data["virtual_sitesn"].append({
                    "vs_id":        vs_id,
                    "n_constructors": n_constructors,
                    "constructors":  constructors   # list of (bead_id, weight)
                })

        elif section == "exclusions":
            # Format: bead_i  bead_j  bead_k  ...
            # Each line declares that bead_i excludes interactions with the others
            parts = line.split(";")[0].split()
            if len(parts) >= 2 and parts[0].isdigit():
                source = int(parts[0])
                targets = [int(p) for p in parts[1:] if p.isdigit()]
                data["exclusions"].append({
                    "source":  source,
                    "targets": targets
                })

    # Assign unique types to all atoms (base_type + 2 random digits)
    utype_map = assign_unique_types(data["atoms"])
    for a in data["atoms"]:
        a["unique_type"] = utype_map[a["id"]]

    return data


# ─────────────────────────────────────────
# Writers
# ─────────────────────────────────────────

def compute_vsite_coords(vs_entry, gro_coords_nm):
    """
    Computes the position (nm) of a virtual site as a weighted linear combination:
        r_vs = sum(w_i * r_i)   with sum(w_i) ~ 1.0

    vs_entry    : dict with 'constructors' = [(bead_id, weight), ...]
    gro_coords_nm: dict atomnum -> (x, y, z) in nm

    Returns (x, y, z) in nm, or None if a constructor bead is missing.
    """
    x = y = z = 0.0
    for bead_id, weight in vs_entry["constructors"]:
        pos = gro_coords_nm.get(bead_id)
        if pos is None:
            return None
        x += weight * pos[0]
        y += weight * pos[1]
        z += weight * pos[2]
    return (x, y, z)


def write_pdb(filename, gro_atoms, gro_box, itp_data=None, vsite_mode="A"):
    """
    Writes a CHARMM/NAMD .pdb with coordinates in Angstrom.

    Atom names: taken from the .itp (CG1, CG2...), not from the .gro (types P3, SN0...).

    vsite_mode="A" (default):
      V-sites are written as HETATM with coordinates recomputed from their constructors.
    vsite_mode="B":
      V-sites are omitted entirely from the .pdb (only real beads).

    If itp_data is not provided, the .gro atomname is used as a fallback.
    """
    # Map atomnum -> CG name (CG1, CG2...) from the .itp
    itp_name = {}
    itp_mass_map = {}   # atomnum -> mass (to identify V-sites: mass=0)
    vs_map = {}         # vs_id -> vs_entry (to compute coordinates)

    if itp_data:
        for a in itp_data["atoms"]:
            itp_name[a["id"]]     = a["atom"]
            itp_mass_map[a["id"]] = get_bead_mass(a["type"], a["mass"], a["smiles"])
        for vs in itp_data["virtual_sitesn"]:
            vs_map[vs["vs_id"]] = vs

    # Map atomnum -> nm coordinates (real beads from the .gro only)
    gro_coords = {atom["atomnum"]: (atom["x"], atom["y"], atom["z"])
                  for atom in gro_atoms}

    # Set of IDs that are V-sites (mass=0 AND defined in virtual_sitesn)
    vsite_ids = set(vs_map.keys())

    # IDs of real beads present in the .gro
    gro_ids = set(gro_coords.keys())

    ax, by, cz = [v * NM_TO_ANG for v in gro_box]
    with open(filename, "w") as fh:
        fh.write(
            f"CRYST1{ax:9.3f}{by:9.3f}{cz:9.3f}"
            f"  90.00  90.00  90.00 P 1           1\n"
        )

        written = set()

        # resname and resnum of the first atom (all belong to the same residue)
        resname = gro_atoms[0]["resname"] if gro_atoms else "MOL"
        resnum  = gro_atoms[0]["resnum"]  if gro_atoms else 1

        # 1) Iterate over the atoms in the .gro
        for atom in gro_atoms:
            aid = atom["atomnum"]
            aname = itp_name.get(aid, atom["atomname"])

            if aid in vsite_ids:
                if vsite_mode == "B":
                    # Mode B: omit V-sites from the .pdb entirely
                    continue
                # Mode A: V-site present in .gro -> recompute coords and write HETATM
                vs_entry = vs_map[aid]
                pos_nm = compute_vsite_coords(vs_entry, gro_coords)
                if pos_nm is None:
                    print(f"[WARN] V-site {aname} (id={aid}): constructors not "
                          f"found, using .gro coordinates instead")
                    pos_nm = (atom["x"], atom["y"], atom["z"])
                x = pos_nm[0] * NM_TO_ANG
                y = pos_nm[1] * NM_TO_ANG
                z = pos_nm[2] * NM_TO_ANG
                fh.write(
                    f"HETATM{aid:5d} {aname:<4s} "
                    f"{resname:<4s}{'L':1s}{resnum:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  0.00  0.00\n"
                )
                print(f"[INFO] V-site {aname} (id={aid}) recomputed from "
                      f"{len(vs_entry['constructors'])} constructors")
            else:
                # Real bead: coordinates taken directly from the .gro
                x = atom["x"] * NM_TO_ANG
                y = atom["y"] * NM_TO_ANG
                z = atom["z"] * NM_TO_ANG
                fh.write(
                    f"ATOM  {aid:5d} {aname:<4s} "
                    f"{atom['resname']:<4s}{'L':1s}{atom['resnum']:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n"
                )
            written.add(aid)

        # 2) V-sites NOT present in the .gro (mode A): compute and append at the end
        if itp_data and vsite_mode == "A":
            for vs in itp_data["virtual_sitesn"]:
                vs_id = vs["vs_id"]
                if vs_id in written:
                    continue   # already written in step 1
                pos_nm = compute_vsite_coords(vs, gro_coords)
                if pos_nm is None:
                    print(f"[WARN] V-site id={vs_id}: constructors not found, "
                          f"using position = (0,0,0)")
                    pos_nm = (0.0, 0.0, 0.0)
                x = pos_nm[0] * NM_TO_ANG
                y = pos_nm[1] * NM_TO_ANG
                z = pos_nm[2] * NM_TO_ANG
                aname = itp_name.get(vs_id, f"VS{vs_id}")
                fh.write(
                    f"HETATM{vs_id:5d} {aname:<4s} "
                    f"{resname:<4s}{'L':1s}{resnum:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  0.00  0.00\n"
                )
                written.add(vs_id)
                print(f"[INFO] V-site {aname} (id={vs_id}) computed from "
                      f"{len(vs['constructors'])} constructors")

        fh.write("END\n")
    n_written = len(written)
    print(f"[OK] PDB        -> {filename}  ({n_written} atoms)")


def write_topology(filename, itp_data, use_min=False, vsite_mode="A"):
    """
    Writes a CHARMM topology (.top) for NAMD/psfgen (compatible with VMD 1.9.3).

    vsite_mode="A" (default):
      V-sites as ATOM of type VS_CGN (mass=0.001) in a separate GROUP.
      epsilon=0 in the .prm neutralizes them. Compatible with psfgen VMD 1.9.3.
      NAMD .conf: exclude scaled1-4, rigidBonds all, cosAngles on.

    vsite_mode="B":
      V-sites removed entirely from the .top.
      Only real beads. Bonds/angles/impropers involving a V-site
      are also omitted. The resulting .top is identical to that of a
      molecule with no V-sites.
    """
    molname      = itp_data["molname"] or "MOL"
    atm_list_all = itp_data["atoms"]
    bond_list    = itp_data["bonds"]
    const_list   = itp_data["constraints"]
    ang_list     = itp_data["angles"]
    improper_list= itp_data["impropers"]

    # V-site IDs (always identified, regardless of mode)
    vs_ids_all = {vs["vs_id"] for vs in itp_data.get("virtual_sitesn", [])}

    # In mode B: filter the atom and connection lists to exclude V-sites
    if vsite_mode == "B":
        atm_list  = [a for a in atm_list_all if a["id"] not in vs_ids_all]
        vs_ids    = set()   # no active V-sites
        # Filter bonds/constraints/angles/impropers touching a V-site
        bond_list  = [b for b in bond_list
                      if b["i"] not in vs_ids_all and b["j"] not in vs_ids_all]
        const_list = [c for c in const_list
                      if c["i"] not in vs_ids_all and c["j"] not in vs_ids_all]
        ang_list   = [a for a in ang_list
                      if a["i"] not in vs_ids_all
                      and a["j"] not in vs_ids_all
                      and a["k"] not in vs_ids_all]
        improper_list = [d for d in improper_list
                         if d["i"] not in vs_ids_all
                         and d["j"] not in vs_ids_all
                         and d["k"] not in vs_ids_all
                         and d["l"] not in vs_ids_all]
    else:
        atm_list = atm_list_all
        vs_ids   = vs_ids_all

    # Map: atom_id -> unique type (base_type + 2 digits, e.g. SN082)
    # For V-sites in mode A: prefix VS_ onto the unique_type to distinguish them
    effective_type = {}
    for a in atm_list:
        if a["id"] in vs_ids:
            effective_type[a["id"]] = f"VS_{a['atom']}"
        else:
            effective_type[a["id"]] = a["unique_type"]

    # type_order: all types in order of appearance (one per atom = all unique)
    type_order = []
    type_to_info = {}
    for a in atm_list:
        etype = effective_type[a["id"]]
        if etype not in type_to_info:
            type_order.append(etype)
            is_vs = a["id"] in vs_ids
            type_to_info[etype] = {
                "smiles": a["smiles"],
                "base_type": a["type"],
                "mass": 0.001 if is_vs else get_bead_mass(a["type"], a["mass"], a["smiles"])
            }

    atom_idx = {a["id"]: a["atom"] for a in atm_list}

    # Total charge (active atoms only)
    total_charge = sum(a["charge"] for a in atm_list)

    with open(filename, "w") as fh:
        fh.write("! Automatically generated CHARMM topology\n")
        fh.write(f"! Molecule: {molname}\n")
        fh.write("! gro_itp_to_charmm_v3.py  (compatible with VMD 1.9.3 / psfgen)\n")
        if use_min:
            fh.write("! Mode: minimization (#ifdef min active)\n")
        else:
            fh.write("! Mode: normal simulation (constraints active)\n")
        if vsite_mode == "A" and vs_ids:
            fh.write(f"! V-site mode: A  ({len(vs_ids)} V-sites as light beads, mass=0.001)\n")
            fh.write("! In a separate GROUP -> implicit exclusions without EXCLUSION/LONEPAIR\n")
            fh.write("! Required NAMD .conf:\n")
            fh.write("!   exclude        scaled1-4\n")
            fh.write("!   rigidBonds     all\n")
            fh.write("!   cosAngles      on\n")
        elif vsite_mode == "B" and vs_ids_all:
            fh.write(f"! V-site mode: B  ({len(vs_ids_all)} V-sites removed from .top)\n")
            fh.write("! Bonds/angles/impropers touching V-sites are also omitted\n")
        fh.write(f"{len(type_order)} 1\n\n")

        fh.write("! Generic types:\n")
        for idx, atype in enumerate(type_order, 1):
            info   = type_to_info[atype]
            mass   = info["mass"]
            smiles = info["smiles"]
            fh.write(f"MASS {idx:5d}  {atype:<8s}{mass:8.3f} ! {smiles}\n")
        fh.write("\n")

        fh.write(f"! Residue: {molname}\n")
        fh.write(f"RESI {molname:<6s} {total_charge:6.3f}\n")

        # GROUP 1: real beads
        fh.write("GROUP\n")
        for a in atm_list:
            if a["id"] in vs_ids:
                continue   # V-sites go in their own GROUP
            etype = effective_type[a["id"]]
            fh.write(
                f"ATOM  {a['atom']:<6s} {etype:<8s} {a['charge']:6.3f}    ! {a['type']} {a['smiles']}\n"
            )

        # GROUP 2: V-sites (separate GROUP = implicit exclusions in CHARMM)
        if vs_ids:
            fh.write("GROUP\n")
            for a in atm_list:
                if a["id"] not in vs_ids:
                    continue
                etype = effective_type[a["id"]]
                fh.write(
                    f"ATOM  {a['atom']:<6s} {etype:<8s} {a['charge']:6.3f}    ! V-site {a['type']} mass=0.001\n"
                )

        fh.write("\n!\n")

        # BOND: regular bonds
        all_connections = []
        for b in bond_list:
            all_connections.append((b["i"], b["j"], "bond"))
        # BOND: constraints (fixed distances -> CHARMM treats them as rigid bonds)
        for c in const_list:
            all_connections.append((c["i"], c["j"], "cons"))

        for i, j, kind in all_connections:
            a1 = atom_idx.get(i, f"?{i}")
            a2 = atom_idx.get(j, f"?{j}")
            comment = "! constraint" if kind == "cons" else ""
            fh.write(f"BOND  {a1:<6s} {a2:<6s}   {comment}\n")

        fh.write("\n!\n")
        for ang in ang_list:
            a1 = atom_idx.get(ang["i"], f"?{ang['i']}")
            a2 = atom_idx.get(ang["j"], f"?{ang['j']}")
            a3 = atom_idx.get(ang["k"], f"?{ang['k']}")
            fh.write(f"ANGLE {a1:<6s} {a2:<6s} {a3:<6s}\n")

        if improper_list:
            fh.write("\n!\n")
            for imp in improper_list:
                a1 = atom_idx.get(imp["i"], f"?{imp['i']}")
                a2 = atom_idx.get(imp["j"], f"?{imp['j']}")
                a3 = atom_idx.get(imp["k"], f"?{imp['k']}")
                a4 = atom_idx.get(imp["l"], f"?{imp['l']}")
                fh.write(f"IMPH  {a1:<6s} {a2:<6s} {a3:<6s} {a4:<6s}\n")

        # ── V-SITE NOTES (mode A only, informational) ──
        vs_list = itp_data.get("virtual_sitesn", [])
        if vs_list and vsite_mode == "A":
            fh.write("\n!\n")
            fh.write("! Virtual sites: position computed as a linear combination\n")
            fh.write("! r_vs = sum(w_i * r_i) with sum(w_i) ~ 1.0\n")
            fh.write("!\n")
            # atom_idx may not have the vs_ids keys if vsite_mode=B,
            # but in mode A it does
            atom_idx_all = {a["id"]: a["atom"] for a in atm_list_all}
            for vs in vs_list:
                vs_name = atom_idx_all.get(vs["vs_id"], f"VS{vs['vs_id']}")
                fh.write(f"! VS {vs_name:<6s} <-")
                for bead_id, weight in vs["constructors"]:
                    bname = atom_idx_all.get(bead_id, f"?{bead_id}")
                    fh.write(f"  {bname}*{weight:.4f}")
                fh.write("\n")

        excl_list = itp_data.get("exclusions", [])
        if excl_list and vsite_mode == "A":
            fh.write("\n!\n")
            fh.write(f"! {len(excl_list)} exclusion lines from the .itp ignored\n")
            fh.write("! (handled via a separate GROUP for V-sites)\n")

        fh.write("\nEND\n")
    print(f"[OK] Topology  -> {filename}")



def _build_active_atoms(itp_data, vsite_mode):
    """
    Returns (atm_list, bond_list, const_list, ang_list, dih_list, imp_list,
             vs_ids, utype_map, base_type_map, atom_name_map)
    filtering V-sites according to vsite_mode.
    """
    vs_ids_all = {vs["vs_id"] for vs in itp_data.get("virtual_sitesn", [])}

    if vsite_mode == "B":
        vs_ids     = set()
        atm_list   = [a for a in itp_data["atoms"] if a["id"] not in vs_ids_all]
        bond_list  = [b for b in itp_data["bonds"]
                      if b["i"] not in vs_ids_all and b["j"] not in vs_ids_all]
        const_list = [c for c in itp_data["constraints"]
                      if c["i"] not in vs_ids_all and c["j"] not in vs_ids_all]
        ang_list   = [a for a in itp_data["angles"]
                      if a["i"] not in vs_ids_all
                      and a["j"] not in vs_ids_all
                      and a["k"] not in vs_ids_all]
        dih_list   = [d for d in itp_data["dihedrals"]
                      if d["i"] not in vs_ids_all
                      and d["j"] not in vs_ids_all
                      and d["k"] not in vs_ids_all
                      and d["l"] not in vs_ids_all]
        imp_list   = [d for d in itp_data["impropers"]
                      if d["i"] not in vs_ids_all
                      and d["j"] not in vs_ids_all
                      and d["k"] not in vs_ids_all
                      and d["l"] not in vs_ids_all]
    else:
        vs_ids     = vs_ids_all
        atm_list   = itp_data["atoms"]
        bond_list  = itp_data["bonds"]
        const_list = itp_data["constraints"]
        ang_list   = itp_data["angles"]
        dih_list   = itp_data["dihedrals"]
        imp_list   = itp_data["impropers"]

    utype_map = {}
    for a in atm_list:
        utype_map[a["id"]] = f"VS_{a['atom']}" if a["id"] in vs_ids else a["unique_type"]

    base_type_map = {a["id"]: a["type"]  for a in atm_list}
    atom_name_map = {a["id"]: a["atom"]  for a in atm_list}

    return (atm_list, bond_list, const_list, ang_list, dih_list, imp_list,
            vs_ids, utype_map, base_type_map, atom_name_map)


def write_bonds_prm(filename, itp_data, vsite_mode="A"):
    """
    Writes <prefix>_bonds.prm with BONDS, ANGLES, DIHEDRALS, IMPROPERS.
    WITHOUT a NONBONDED or NBFIX section (that goes in _lj.prm).

    Uses per-atom unique types (unique_type) so that every bond has
    its own entry with no collisions between beads sharing a base type.

    Conversions:
      Bond  k : kJ/mol/nm2 / 836.8 -> kcal/mol/A2
      Bond  r0: nm * 10             -> A
      Angle k (funct=2 cos): kJ/mol / 8.368 -> kcal/mol
      Angle k (funct=1 harm): kJ/mol/rad2 / 8.368 -> kcal/mol/rad2
      Dihedral/Improper k: kJ/mol / 4.184 -> kcal/mol
      Constraints: k=0 (fixed distance, use rigidBonds in NAMD)
    """
    (atm_list, bond_list, const_list, ang_list, dih_list, imp_list,
     vs_ids, utype_map, base_type_map, atom_name_map) = \
        _build_active_atoms(itp_data, vsite_mode)

    with open(filename, "w") as fh:
        fh.write("! CHARMM parameters (BONDS/ANGLES/DIHEDRALS/IMPROPERS)\n")
        fh.write(f"! Molecule : {itp_data['molname']}\n")
        fh.write("! Usage    : load together with <prefix>_lj.prm in NAMD\n")
        fh.write("! GROMACS Martini 2 -> CHARMM/NAMD conversions:\n")
        fh.write("!   Bond k  : kJ/mol/nm2 / 836.8  -> kcal/mol/A2\n")
        fh.write("!   Bond r0 : nm * 10             -> A\n")
        fh.write("!   Angle k (funct=2 cos): kJ/mol / 8.368 -> kcal/mol\n")
        fh.write("!   Angle k (funct=1 harm): kJ/mol/rad2 / 8.368 -> kcal/mol/rad2\n")
        fh.write("!   Dihedral/Improper k: kJ/mol / 4.184 -> kcal/mol\n")
        fh.write("!   Constraints: k=0 (fixed distance, use rigidBonds in NAMD)\n")
        fh.write("\n")

        # ── BONDS ──
        fh.write("BONDS\n!\n")
        fh.write("!V(bond) = Kb*(b - b0)**2\n")
        fh.write("!Kb [kcal/mol/A**2]  b0 [A]\n")
        fh.write("!B1           B2             Kb           b0       ! atoms\n!\n")

        for b in bond_list:
            t1 = utype_map.get(b["i"], "?")
            t2 = utype_map.get(b["j"], "?")
            n1 = atom_name_map.get(b["i"], f"?{b['i']}")
            n2 = atom_name_map.get(b["j"], f"?{b['j']}")
            kb = b["force_kJ"] / BOND_K_CONV
            r0 = b["length_nm"] * NM_TO_ANG
            fh.write(f"{t1:<12s} {t2:<12s} {kb:10.6f}  {r0:8.4f}   ! bond {n1}-{n2}\n")

        for c in const_list:
            t1 = utype_map.get(c["i"], "?")
            t2 = utype_map.get(c["j"], "?")
            n1 = atom_name_map.get(c["i"], f"?{c['i']}")
            n2 = atom_name_map.get(c["j"], f"?{c['j']}")
            r0 = c["length_nm"] * NM_TO_ANG
            fh.write(f"{t1:<12s} {t2:<12s}  15.000000  {r0:8.4f}   ! constraint {n1}-{n2} (rigidBonds)\n")

        # ── ANGLES ──
        fh.write("\nANGLES\n!\n")
        fh.write("!V(cosine) = K*(cos(theta)-cos(theta0))**2  [funct=2, Martini]\n")
        fh.write("!V(harm)   = K*(theta-theta0)**2            [funct=1]\n")
        fh.write("!K [kcal/mol]  theta0 [degrees]\n")
        fh.write("!Note: 'cos' indicates a cosine potential (cosAngles on in NAMD)\n")
        fh.write("!B1           B2           B3             K         theta0   atoms\n!\n")
        for ang in ang_list:
            t1 = utype_map.get(ang["i"], "?")
            t2 = utype_map.get(ang["j"], "?")
            t3 = utype_map.get(ang["k"], "?")
            n1 = atom_name_map.get(ang["i"], f"?{ang['i']}")
            n2 = atom_name_map.get(ang["j"], f"?{ang['j']}")
            n3 = atom_name_map.get(ang["k"], f"?{ang['k']}")
            k_ch   = ang["force_kJ"] / ANGLE_K_CONV
            theta0 = ang["angle_deg"]
            atype  = "cos" if ang["funct"] == 2 else "harm"
            fh.write(
                f"{t1:<12s} {t2:<12s} {t3:<12s} {k_ch:10.6f} {theta0:8.2f}   ! {atype} {n1}-{n2}-{n3}\n"
            )

        # ── proper DIHEDRALS ──
        fh.write("\nDIHEDRALS\n!\n")
        fh.write("!V(dihedral) = Kpsi*(1+cos(n*psi-delta))\n")
        fh.write("!Kpsi [kcal/mol]  n [mult]  delta [degrees]\n!\n")
        if dih_list:
            for d in dih_list:
                t1 = utype_map.get(d["i"], "X")
                t2 = utype_map.get(d["j"], "X")
                t3 = utype_map.get(d["k"], "X")
                t4 = utype_map.get(d["l"], "X")
                n1 = atom_name_map.get(d["i"], f"?{d['i']}")
                n2 = atom_name_map.get(d["j"], f"?{d['j']}")
                n3 = atom_name_map.get(d["k"], f"?{d['k']}")
                n4 = atom_name_map.get(d["l"], f"?{d['l']}")
                kd = d["kd"] / KCAL_PER_KJ
                fh.write(
                    f"{t1:<12s} {t2:<12s} {t3:<12s} {t4:<12s} "
                    f"{kd:8.4f} {d['mult']:2d} {d['phase']:8.2f}   ! {n1}-{n2}-{n3}-{n4}\n"
                )
        else:
            fh.write("! (no proper dihedrals)\n")

        # ── IMPROPERS (funct=2 Martini dihedrals) ──
        fh.write("\nIMPROPER\n!\n")
        fh.write("!V(improper) = Kpsi*(psi-psi0)**2  or  Kpsi*(1+cos(n*psi-delta))\n")
        fh.write("!Kpsi [kcal/mol]  psi0 [degrees]\n!\n")
        if imp_list:
            for d in imp_list:
                t1 = utype_map.get(d["i"], "X")
                t2 = utype_map.get(d["j"], "X")
                t3 = utype_map.get(d["k"], "X")
                t4 = utype_map.get(d["l"], "X")
                n1 = atom_name_map.get(d["i"], f"?{d['i']}")
                n2 = atom_name_map.get(d["j"], f"?{d['j']}")
                n3 = atom_name_map.get(d["k"], f"?{d['k']}")
                n4 = atom_name_map.get(d["l"], f"?{d['l']}")
                kd = d["kd"] / KCAL_PER_KJ
                fh.write(
                    f"{t1:<12s} {t2:<12s} {t3:<12s} {t4:<12s} "
                    f"{kd:8.4f} {d['mult']:2d} {d['phase']:8.2f}   ! {n1}-{n2}-{n3}-{n4}\n"
                )
        else:
            fh.write("! (no impropers)\n")

        fh.write("\nEND\n")
    print(f"[OK] Bonds/Angles -> {filename}")


def write_lj_prm(filename, itp_data, vsite_mode="A", martini_data=None):
    """
    Writes <prefix>_lj.prm with NONBONDED (unique types) + NBFIX (all pairs).

    NONBONDED: one entry per unique type, placeholder values from the base
               Martini type (same values as the reference file).
               For V-sites in mode A: epsilon=0, mass=0.001.

    NBFIX: all pairs (i, j) of unique types with i <= j (upper triangle).
           Epsilon and Rmin are looked up in the Martini file's NBFIX table by
           (base_type_i, base_type_j). If the pair does not exist, the
           geometric product of the individual epsilons is used as a fallback.

    If martini_data is None, only a comment is written indicating that
    the Martini file is required.
    """
    (atm_list, _, _, _, _, _,
     vs_ids, utype_map, base_type_map, atom_name_map) = \
        _build_active_atoms(itp_data, vsite_mode)

    # Ordered list of active atoms used to generate pairs
    active_atoms = atm_list   # already filtered according to vsite_mode

    with open(filename, "w") as fh:
        fh.write("! Martini LJ parameters (NONBONDED + NBFIX)\n")
        fh.write(f"! Molecule : {itp_data['molname']}\n")
        fh.write("! Usage    : load together with <prefix>_bonds.prm in NAMD\n")
        if not martini_data:
            fh.write("! WARNING: without --martini-prm, this file is empty.\n")
            fh.write("!          Specify --martini-prm <file> to generate it.\n")
            fh.write("\nEND\n")
            print(f"[OK] LJ           -> {filename}  (no Martini data)")
            return

        nb_table  = martini_data["nonbonded"]   # {base_type: (mass, eps, rmin2)}
        fix_table = martini_data["nbfix"]        # {(ti,tj): (eps, rmin)}

        # ── NONBONDED ──
        fh.write("\nNONBONDED\n")
        for a in active_atoms:
            etype    = utype_map[a["id"]]
            base     = base_type_map[a["id"]]
            is_vsite = a["id"] in vs_ids
            mass     = 0.001 if is_vsite else get_bead_mass(base, a["mass"], a["smiles"])

            if is_vsite:
                # V-site: epsilon=0 as a placeholder (real LJ is 0 via NBFIX)
                fh.write(
                    f"{etype:<12s} {mass:6.4f}  -0.000000  2.3500   ! V-site {a['atom']} DO NOT USE\n"
                )
            elif base in nb_table:
                _, eps, rmin2 = nb_table[base]
                fh.write(
                    f"{etype:<12s} {mass:6.3f}  {eps:10.6f}  {rmin2:.4f}   ! {base} DO NOT USE\n"
                )
            else:
                print(f"[WARN] Type '{base}' not in the Martini file's NONBONDED -> placeholder")
                fh.write(
                    f"{etype:<12s} {mass:6.3f}   0.000000  2.3500   ! WARN: '{base}' not found\n"
                )

        # ── NBFIX ──
        fh.write("\nNBFIX\n")
        fh.write("! type_i          type_j          epsilon        Rmin\n")
        fh.write("! (unique type pairs mapped from Martini base types)\n!\n")

        n_warn = 0
        # Generate all unique pairs (i <= j) for the upper triangle
        for idx_i, ai in enumerate(active_atoms):
            for aj in active_atoms[idx_i:]:
                ti_uniq = utype_map[ai["id"]]
                tj_uniq = utype_map[aj["id"]]
                bi      = base_type_map[ai["id"]]
                bj      = base_type_map[aj["id"]]

                # Look up the NBFIX table by pair of base types
                pair_eps, pair_rmin = None, None
                for key in [(bi, bj), (bj, bi)]:
                    if key in fix_table:
                        pair_eps, pair_rmin = fix_table[key]
                        break

                if pair_eps is not None:
                    fh.write(
                        f"{ti_uniq:<16s} {tj_uniq:<16s} {pair_eps:14.8f}  {pair_rmin:.8f}   ! {bi} x {bj}\n"
                    )
                else:
                    # Pair not found: use the geometric product of individual epsilons
                    eps_i = nb_table.get(bi, (0, 0.0, 2.35))[1]
                    eps_j = nb_table.get(bj, (0, 0.0, 2.35))[1]
                    rmin_i = nb_table.get(bi, (0, 0.0, 2.35))[2]
                    rmin_j = nb_table.get(bj, (0, 0.0, 2.35))[2]
                    import math
                    fallback_eps  = -math.sqrt(abs(eps_i) * abs(eps_j))
                    fallback_rmin = rmin_i + rmin_j
                    n_warn += 1
                    fh.write(
                        f"{ti_uniq:<16s} {tj_uniq:<16s} {fallback_eps:14.8f}  {fallback_rmin:.8f}"
                        f"   ! WARN: ({bi},{bj}) not in NBFIX, geometric fallback\n"
                    )

        if n_warn > 0:
            print(f"[WARN] {n_warn} NBFIX pairs not found in the Martini file -> "
                  f"geometric epsilon used as a fallback")

        fh.write("\nEND\n")
    print(f"[OK] LJ           -> {filename}")


# ─────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Converts Martini 2 .gro + .itp to CHARMM/NAMD files (.pdb, .top, _bonds.prm, _lj.prm)"
    )
    parser.add_argument("gro_file", help="GROMACS coordinate file (.gro)")
    parser.add_argument("itp_file", help="GROMACS topology file (.itp)")
    parser.add_argument("prefix",   nargs="?", default=None,
                        help="Prefix for output files (default: molname from the .itp)")
    parser.add_argument("--use-min", action="store_true", default=False,
                        help="Use the .itp's #ifdef min block (minimization). "
                             "Default: #else block (simulation with constraints)")
    parser.add_argument(
        "--vsite-mode", choices=["A", "B"], default="A",
        metavar="{A,B}",
        help=(
            "Virtual site handling (default: A).\n"
            "  A: V-site as a light bead (mass=0.001, type VS_<atom>, epsilon=0,\n"
            "     separate GROUP in .top). Compatible with psfgen VMD 1.9.3.\n"
            "     NAMD .conf: exclude scaled1-4, rigidBonds all, cosAngles on.\n"
            "  B: Remove V-sites from the .pdb/.top/.prm entirely.\n"
            "     Bonds/angles/impropers touching a V-site are also omitted.\n"
            "     Useful when V-sites are only used for visualization."
        )
    )
    parser.add_argument(
        "--martini-prm", default=None, metavar="FILE",
        help=(
            "Martini .prm file with a NONBONDED section (optional).\n"
            "Used to inherit epsilon and Rmin/2 for the generated unique types.\n"
            "If not specified, the NONBONDED entries for real beads are left commented out.\n"
            "Example: --martini-prm martini_v2.prm"
        )
    )
    args = parser.parse_args()

    for f in [args.gro_file, args.itp_file]:
        if not os.path.isfile(f):
            sys.stderr.write(f"ERROR: File not found: {f}\n")
            sys.exit(1)

    title, gro_atoms, gro_box = parse_gro(args.gro_file)
    itp_data = parse_itp(args.itp_file, use_min=args.use_min)

    molname = itp_data["molname"] if itp_data["molname"] else "MOL"
    prefix  = args.prefix if args.prefix else molname

    # Count V-sites (beads with virtual_sitesn defined)
    n_vsites     = len(itp_data.get("virtual_sitesn", []))
    n_exclusions = len(itp_data.get("exclusions", []))
    n_real_atoms = len(itp_data["atoms"]) - n_vsites

    print(f"[INFO] .gro title       : {title}")
    print(f"[INFO] Molecule         : {molname}")
    print(f"[INFO] .gro atoms       : {len(gro_atoms)}")
    print(f"[INFO] .itp atoms       : {len(itp_data['atoms'])} "
          f"({n_real_atoms} real + {n_vsites} V-sites)")
    print(f"[INFO] Bonds            : {len(itp_data['bonds'])}")
    print(f"[INFO] Constraints      : {len(itp_data['constraints'])}")
    print(f"[INFO] Angles           : {len(itp_data['angles'])}")
    print(f"[INFO] Proper dihedrals : {len(itp_data['dihedrals'])}")
    print(f"[INFO] Impropers        : {len(itp_data['impropers'])}")
    print(f"[INFO] Virtual sites    : {n_vsites}")
    print(f"[INFO] Exclusions       : {n_exclusions}")
    print(f"[INFO] Output prefix    : {prefix}")
    print(f"[INFO] Min. mode        : {args.use_min}")
    print(f"[INFO] V-site mode      : {args.vsite_mode}")
    print(f"[INFO] Martini .prm     : {args.martini_prm or '(not specified)'}\n")

    # Load Martini LJ parameters if the file was specified
    martini_data = None
    if args.martini_prm:
        martini_data = parse_martini_prm(args.martini_prm)
        n_nb  = len(martini_data["nonbonded"])
        n_fix = len(martini_data["nbfix"]) // 2   # each pair stored twice
        print(f"[INFO] NONBONDED types loaded : {n_nb}")
        print(f"[INFO] NBFIX pairs loaded     : {n_fix}")
        # Check .itp base types against the Martini file's NONBONDED
        base_types_itp = {a["type"] for a in itp_data["atoms"]}
        missing = base_types_itp - set(martini_data["nonbonded"].keys())
        if missing:
            print(f"[WARN] Types not in Martini NONBONDED: {sorted(missing)}")
        print()

    write_pdb(f"{prefix}.pdb", gro_atoms, gro_box,
              itp_data=itp_data, vsite_mode=args.vsite_mode)
    write_topology(f"{prefix}.top", itp_data,
                   use_min=args.use_min, vsite_mode=args.vsite_mode)
    write_bonds_prm(f"{prefix}_bonds.prm", itp_data,
                    vsite_mode=args.vsite_mode)
    write_lj_prm(f"{prefix}_lj.prm", itp_data,
                 vsite_mode=args.vsite_mode, martini_data=martini_data)


if __name__ == "__main__":
    main()
