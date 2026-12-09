#!/usr/bin/env python
"""
cg_mapper_extended.py — CG-Mapper engine, EXTENDED functional-group dictionary
(embedded in cg_mapper.py; tried first)


Supported inputs : SMILES string, .sdf, .mol, .mol2, .pdb
Outputs          : .gro, .itp (GROMACS), 2D bead image (PNG 300 DPI),
                   all-atom PDB, CG PDB (beads at centre of mass)

Usage
-----
  python cg_mapper.py "c1ccccc1" mol.gro mol.itp
  python cg_mapper.py molecule.sdf mol.gro mol.itp --img map.png
  python cg_mapper.py molecule.pdb mol.gro mol.itp --img map.png \\
         --pdb_aa aa.pdb --pdb_cg cg.pdb --nconfs 50 \\
         --n_iter 4 --max_bead_size 4 --no_http
"""

import os
import sys
import re
import math
import random
import argparse
import itertools

import numpy as np
import requests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse

from rdkit import Chem
from rdkit.Chem import AllChem, ChemicalFeatures, rdMolDescriptors
from rdkit import RDConfig
from scipy.sparse.csgraph import floyd_warshall
from scipy.spatial import ConvexHull

# ─────────────────────────────────────────────────────────────────
#  Martini constants
# ─────────────────────────────────────────────────────────────────
MARTINI_BOND_K        = 1250.0       # kJ mol⁻¹ nm⁻²  —  flexible bond
# NOTE: MARTINI_BOND_K_MIN is intentionally ~4 orders of magnitude larger
# than MARTINI_BOND_K.  It is used ONLY as a stiff harmonic restraint inside
# the '#ifdef min' block of the .itp (energy-minimisation phase) to hold
# ring geometry rigid.  The large value is correct per Martini convention;
# it is NOT a typo of MARTINI_BOND_K.
MARTINI_BOND_K_MIN    = 5_000_000.0  # kJ mol⁻¹ nm⁻²  —  ring constraint (min phase)
MARTINI_ANGLE_K       = 25.0
MARTINI_DIHEDRAL_K    = 500.0
MARTINI_MASS_REGULAR  = 72.0
MARTINI_MASS_SMALL    = 45.0

# ─────────────────────────────────────────────────────────────────
#  Session-level ALOGPS cache  (avoids repeated HTTP for same SMILES)
# ─────────────────────────────────────────────────────────────────
_ALOGPS_CACHE: dict = {}


# ═════════════════════════════════════════════════════════════════
#  I/O  —  molecule loading
# ═════════════════════════════════════════════════════════════════

def load_molecule(input_str):
    """
    Load molecule from SMILES string or 3-D file (.sdf/.mol/.mol2/.pdb).
    Returns (mol, has_3d).
    """
    mol = None

    if os.path.isfile(input_str):
        ext = os.path.splitext(input_str)[1].lower()
        if ext in ('.sdf', '.mol'):
            suppl = Chem.SDMolSupplier(input_str, removeHs=False, sanitize=False)
            mol = next((m for m in suppl if m is not None), None)
        elif ext == '.mol2':
            mol = Chem.MolFromMol2File(input_str, removeHs=False, sanitize=False)
        elif ext == '.pdb':
            mol = Chem.MolFromPDBFile(input_str, removeHs=False, sanitize=False)
        else:
            with open(input_str) as fh:
                smi_line = fh.readline().strip().split()[0]
            mol = Chem.MolFromSmiles(smi_line, sanitize=False)
    else:
        mol = Chem.MolFromSmiles(input_str, sanitize=False)

    if mol is None:
        print("Error: could not load molecule. Check format / file path.")
        sys.exit(1)

    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        print(f"Warning: full sanitization failed ({e}). Retrying partial…")
        try:
            Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
        except Exception as e2:
            print(f"Error: could not sanitize molecule: {e2}")
            sys.exit(1)

    has_3d = mol.GetNumConformers() > 0
    mol = Chem.RemoveHs(mol)
    return mol, has_3d


def read_DG_data(dgfile):
    """Read ΔG_OW fragment data into a dictionary."""
    dg = {}
    with open(dgfile) as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) == 2:
                dg[parts[0]] = float(parts[1])
    return dg


# ═════════════════════════════════════════════════════════════════
#  Graph / matrix helpers
# ═════════════════════════════════════════════════════════════════

def include_weights(A, w):
    A_weighted = np.copy(A)
    for i, weight in enumerate(w):
        A_weighted[i, i] = weight
    return A_weighted


def get_weights(groups, w_init, path_matrix):
    return [get_avgmass(node, w_init) * get_size(node, path_matrix)
            for node in groups]

def rank_nodes(A):
    """Spectral ranking of nodes via the leading eigenvector of A.

    Fix: when all scores are zero (disconnected graph or all-zero matrix)
    the original code divided by 1e-9 producing 0/1e-9 ≈ 0 for all nodes,
    which masked the real problem and silently yielded arbitrary ties.
    We now detect this degenerate case and return a single global tie so
    every node is treated equally — the correct behaviour.
    """
    vals, vecs = np.linalg.eigh(A)
    maxval = np.argmax(vals)
    scores = np.absolute(vecs[:, maxval])

    min_score = np.amin(scores)
    if min_score <= 0 or np.isnan(min_score) or not np.isfinite(min_score):
        # Degenerate: return uniform scores so all nodes tie globally.
        scores = np.ones(len(scores))
        ties = [list(range(len(scores)))]
        return scores, ties

    scores = scores / min_score

    ranked = np.argsort(scores)
    ties, sublist = [], []
    score_prev = scores[ranked[0]]
    for i in ranked:
        score_i = scores[i]
        if np.isclose(score_i, score_prev):
            sublist.append(i)
        else:
            ties.append(sublist)
            sublist = [i]
        score_prev = score_i
    ties.append(sublist)

    return scores, ties


def get_size(comp, path_matrix):
    if not comp:
        return 0
    sub = path_matrix[np.ix_(comp, comp)]
    return sub.max()


def get_avgmass(comp, masses):
    return sum(masses[i] for i in comp) / len(comp)


def get_paths(A_atom, mol):
    """Shortest-path matrix weighted by periodic-table row.

    Fixes vs original:
    * j starts at i+1 (not i) — self-path loop caused infinite while.
    * Both triangles filled so sub.max() in get_size is always correct.
    """
    dist_matrix, preds = floyd_warshall(
        csgraph=A_atom, directed=False, return_predecessors=True)
    n_atoms = mol.GetNumAtoms()
    row_weights = [1 if at.GetAtomicNum() <= 10 else 2
                   for at in mol.GetAtoms()]
    path_matrix = np.zeros(dist_matrix.shape)
    for i in range(n_atoms - 1):
        for j in range(i + 1, n_atoms):   # BUG FIX: i+1, not i
            if preds[i, j] < 0:           # disconnected pair
                continue
            min_path, node = 0, j
            while node != i:
                min_path += row_weights[node]
                node = preds[i, node]
            min_path += row_weights[i]
            path_matrix[i, j] = min_path
            path_matrix[j, i] = min_path  # BUG FIX: fill lower triangle
    return path_matrix


# ═════════════════════════════════════════════════════════════════
#  Ring handling
# ═════════════════════════════════════════════════════════════════

def get_ring_atoms(mol):
    rings = mol.GetRingInfo().AtomRings()
    ring_systems = []
    for ring in rings:
        ring_atoms = set(ring)
        new_systems = []
        for system in ring_systems:
            if ring_atoms.intersection(system):
                ring_atoms = ring_atoms.union(system)
            else:
                new_systems.append(system)
        new_systems.append(ring_atoms)
        ring_systems = new_systems
    return [list(r) for r in ring_systems]


def group_rings(A, ring_atoms, matched_maps, moli, max_bead_size=3, _depth=0):
    new_groups = []
    edge_frags = {
        # Ring C=C (explicit/kekulized double bond) — matched FIRST and with
        # top priority so the two atoms of a ring double bond always land in
        # the SAME bead. The plain "[R1][R1]"-style patterns below use the
        # SMARTS *default* bond, which only matches single-or-aromatic bonds
        # (never "="); on a ring that RDKit has kekulized (explicit
        # alternating single/double bonds instead of aromatic 1.5-order
        # bonds) that silently skips every double-bonded edge, so the two
        # atoms of the double bond get paired off with their *single*-bonded
        # neighbours instead and end up split across two different beads —
        # exactly the wrong mapping seen in the rendered image, where the
        # ring's C=C is drawn straddling two separate ellipses. "[R]=[R]"
        # explicitly requires a double bond and "[R]" (any ring, R1 or R2)
        # so it also covers fused-ring atoms.
        "[R]=[R]":                    [[0, 1]],
        "[R1][R1][R1][R1][R1][R1]": [[0, 1], [2, 3], [4, 5]],
        "[R1][R1][R1][R1][R1]":     [[0, 1, 2], [2, 3]],
        "[R1][R1][R1][R1]":          [[0, 1], [2, 3]],
        "[R1][R1][R1]":              [[0, 1, 2]],
        "[R1][R1]":                  [[0, 1]],
        "[R2][R1][R2]":              [[0, 1, 2]],
    }

    for substruct, bead_map in edge_frags.items():
        matches = moli.GetSubstructMatches(Chem.MolFromSmarts(substruct))
        for match in matches:
            all_shared = any(all(m in system for m in match)
                             for system in ring_atoms)
            if not all_shared:
                continue
            if substruct == "[R2][R1][R2]":
                if any(set(match).intersection(mj)
                       for mj in matches if mj != match):
                    continue
            for bead in bead_map:
                test_bead = [match[x] for x in bead]
                if not any(any(y in ng for ng in new_groups) for y in test_bead):
                    new_groups.append(test_bead)

    unmapped = [a for ring in ring_atoms
                for a in ring if not any(a in g for g in new_groups)]

    # Guard: do not recurse if nothing was mapped this level (avoids infinite
    # recursion on fully-fused cage molecules like C60 / fullerenes).
    if unmapped and unmapped != list(range(moli.GetNumAtoms())) and _depth < 10:
        unm_smi = Chem.rdmolfiles.MolFragmentToSmiles(moli, unmapped).upper()
        unm_mol = Chem.MolFromSmiles(unm_smi)
        if unm_mol is None:
            unm_smi = Chem.rdmolfiles.MolFragmentToSmiles(
                moli, unmapped, kekuleSmiles=True)
            unm_mol = Chem.MolFromSmiles(unm_smi)
        if unm_mol is not None:
            unmapped_frags = Chem.GetMolFrags(unm_mol)
            for frag in unmapped_frags:
                indices = [unmapped[k] for k in frag]
                # Stop recursing if the fragment has the same atom count as the
                # current mol — means the SMARTS didn't reduce anything.
                if len(indices) >= moli.GetNumAtoms():
                    break
                frag_smi = Chem.rdmolfiles.MolFragmentToSmiles(
                    moli, indices).upper()
                frag_mol = Chem.MolFromSmiles(frag_smi)
                if frag_mol is None:
                    continue
                A_frag = np.asarray(Chem.GetAdjacencyMatrix(frag_mol))
                frag_ring_atoms = get_ring_atoms(frag_mol)
                if frag_ring_atoms:
                    new_beads = group_rings(
                        A_frag, frag_ring_atoms, matched_maps,
                        frag_mol, max_bead_size, _depth + 1)[1]
                else:
                    new_beads = []
                frag_ring_beads = new_beads[:]
                if sum(len(b) for b in frag_ring_beads) < len(frag):
                    path_frag = floyd_warshall(csgraph=A_frag, directed=False)
                    w_frag = [1.0 for _ in frag_mol.GetAtoms()]
                    A_fragw = include_weights(A_frag, w_frag)
                    scores, ties = rank_nodes(A_fragw)
                    comp = [[i] for i in range(frag_mol.GetNumAtoms())]
                    new_beads.extend(
                        spectral_grouping(
                            ties, A_frag, scores, frag_ring_beads,
                            comp, path_frag, 2, matched_maps)[0])
                for bead in new_beads:
                    new_groups.append([indices[x] for x in bead])

    ring_beads = new_groups[:]
    new_groups += matched_maps
    for i in range(A.shape[0]):
        if not any(i in a for a in new_groups):
            new_groups.append([i])
    return ring_beads, new_groups, A


# ═════════════════════════════════════════════════════════════════
#  Spectral mapping
# ═════════════════════════════════════════════════════════════════

def spectral_grouping(ties, A, scores, ring_beads, comp,
                      path_matrix, max_size, matched_maps):
    groups = []
    scorej = 0.0

    for rank in ties:
        new_groups = []
        for node in rank:
            if (any(node in a for a in groups) or
                    any(node in a for a in ring_beads) or
                    any(node in m for m in matched_maps)):
                continue
            test_group = [node]
            connects = A[node]
            bonded = [i for i in np.nonzero(connects)[0]
                      if not (any(i in a for a in groups) or
                              any(i in a for a in matched_maps))]
            bonded_scores = np.asarray([scores[bonded[k]]
                                        for k in range(len(bonded))])
            bonded_sorted = np.argsort(bonded_scores)
            for j in bonded_sorted:
                if test_group == [node]:
                    if any(bonded[j] in a for a in ring_beads):
                        continue
                    if get_size(comp[node] + comp[bonded[j]],
                                path_matrix) <= max_size:
                        scorej = scores[bonded[j]]
                        test_group.append(bonded[j])
                    else:
                        break
                elif np.isclose(scorej, scores[bonded[j]]):
                    test_group.append(bonded[j])
                else:
                    break
            new_groups.append(test_group)

        new_nodes = []
        for group in new_groups:
            for i in range(len(new_nodes)):
                if np.size(np.intersect1d(group, new_nodes[i])) != 0:
                    new_nodes[i] = np.unique(
                        np.concatenate((group, new_nodes[i]),
                                       axis=None)).tolist()
                    break
            else:
                new_nodes.append(group)

        for k in new_nodes[:]:
            compk = []
            for atom in k:
                compk.extend(comp[atom])
            if get_size(compk, path_matrix) > max_size:
                new_nodes.remove(k)
                for x in k:
                    new_nodes.append([x])
        groups = groups + new_nodes

    groups, ring_beads, matched_maps = process_rings(
        ring_beads, matched_maps, groups)
    return groups, ring_beads, matched_maps


def process_rings(ring_beads, matched_maps, groups):
    for bead in ring_beads:
        if not any(any(a in group for a in bead) for group in groups):
            groups.append(bead)
    for match in matched_maps:
        groups.append(match)
    for i in range(len(groups)):
        for bead in ring_beads:
            if np.size(np.intersect1d(bead, groups[i])) != 0:
                groups[i] = np.unique(
                    np.concatenate((groups[i], bead), axis=None)).tolist()
    new_groups = []
    for gi, group_i in enumerate(groups):
        if any(any(atom in bead for bead in new_groups) for atom in group_i):
            continue
        new_group = group_i[:]
        for gj, group_j in enumerate(groups):
            if np.size(np.intersect1d(new_group, group_j)) != 0:
                new_group = np.unique(
                    np.concatenate((new_group, group_j), axis=None)).tolist()
        new_groups.append(new_group)
    groups = new_groups
    new_ring_beads, new_matched_maps = [], []
    for k, group in enumerate(groups):
        for j in range(len(ring_beads)):
            if any(a in ring_beads[j] for a in group):
                new_ring_beads.append([k])
                break
        for p in range(len(matched_maps)):
            if any(a in matched_maps[p] for a in group):
                new_matched_maps.append([k])
                break
    return groups, new_ring_beads, new_matched_maps


def new_connectivity(groups, oldA):
    newA = np.zeros((len(groups), len(groups)), dtype=int)
    for i, gi in enumerate(groups):
        for j, gj in enumerate(groups[i + 1:]):
            for k in gi:
                for l in gj:
                    if oldA[k, l] == 1:
                        newA[i, i + j + 1] = 1
                        newA[i + j + 1, i] = 1
                if newA[i, i + j + 1] == 1:
                    break
    return newA


def iteration(results, itr, A_init, w_init, ring_beads,
              path_matrix, matched_maps, max_bead_size=3):
    results_dict = dict.fromkeys(['A', 'comp'])
    if itr == 0:
        oldA = np.copy(A_init)
        comp = [[i] for i in range(len(w_init))]
        w = w_init[:]
    else:
        oldA = results[itr - 1]['A']
        comp = results[itr - 1]['comp']
        w = get_weights(comp, w_init, path_matrix)

    A_weighted = include_weights(oldA, w)
    scores, ties = rank_nodes(A_weighted)
    groups, ring_beads, matched_maps = spectral_grouping(
        ties, oldA, scores, ring_beads, comp,
        path_matrix, max_bead_size, matched_maps)
    results_dict['A'] = new_connectivity(groups, oldA)

    if itr == 0:
        results_dict['comp'] = groups[:]
    else:
        comp = []
        for gj in groups:
            bead_comp = list(itertools.chain.from_iterable(
                [results[itr - 1]['comp'][x] for x in gj]))
            comp.append(bead_comp)
        results_dict['comp'] = comp[:]
    return results_dict, ring_beads, matched_maps


# ═════════════════════════════════════════════════════════════════
#  Post-processing
# ═════════════════════════════════════════════════════════════════

def lone_atom(ties, A, A_init, scores, ring_beads,
              matched_maps, comp, exclusion_list):
    groups, temp_exclusions = [], []
    for rank in ties:
        for node in rank:
            if len(comp[node]) != 1:
                continue
            test_group = [comp[node][0]]
            temp_exclusions.append(test_group[0])

            connects = A[node]
            bonded = [i for i in np.nonzero(connects)[0]
                      if not any(i in m for m in matched_maps)]
            bonded_scores = np.asarray([scores[bonded[k]]
                                        for k in range(len(bonded))])
            bonded_sorted = np.argsort(bonded_scores)
            # BUG FIX: collect indices to remove first, then delete in one pass
            # (original deleted while iterating j, skipping consecutive matches).
            to_remove = [
                pos for pos, nbor in enumerate(bonded_sorted)
                if any(x in exclusion_list for x in comp[bonded[nbor]])
            ]
            bonded_sorted = np.delete(bonded_sorted, to_remove)
            bonded_scores = np.delete(bonded_scores, to_remove)

            if len(bonded_sorted) == 0:
                groups.append(test_group)
                continue

            aa_bonded = list(np.nonzero(A_init[comp[node][0]])[0])
            stolen_from = []
            score_prev = scores[bonded[bonded_sorted[0]]]
            for j in bonded_sorted:
                scorej = scores[bonded[j]]
                if np.isclose(scorej, score_prev):
                    stolen_from.append(bonded[j])
                    if (len(comp[bonded[j]]) == 2 and
                            len(np.nonzero(A[bonded[j]])[0]) == 1):
                        test_group.extend(comp[bonded[j]])
                    elif any(np.size(np.intersect1d(comp[bonded[j]], ring)) != 0
                             for ring in ring_beads):
                        test_group.extend(comp[bonded[j]])
                    else:
                        for a in aa_bonded:
                            if a in comp[bonded[j]]:
                                test_group.append(a)

            groups.append(test_group)
            n = len(groups) - 1
            for k in stolen_from:
                remaining = comp[k][:]
                for b in comp[k]:
                    if b in groups[n]:
                        remaining.remove(b)
                if remaining:
                    groups.append(remaining)

    exclusion_list.extend(temp_exclusions)
    new_nodes = []
    for group in groups:
        for i in range(len(new_nodes)):
            if np.size(np.intersect1d(group, new_nodes[i])) != 0:
                new_nodes[i] = [int(p) for p in np.unique(
                    np.concatenate((group, new_nodes[i]),
                                   axis=None)).tolist()]
                break
        else:
            new_nodes.append([int(p) for p in group])
    for bead in comp:
        if not any(any(atom in group for group in groups) for atom in bead):
            new_nodes.append(bead)
    new_ring_beads = []
    for ring in ring_beads:
        for i, group in enumerate(new_nodes):
            if any(atom in ring for atom in group) and i not in new_ring_beads:
                new_ring_beads.append(i)
    return new_nodes, new_ring_beads, exclusion_list


def postprocessing(results, ring_atoms, n_iter, A_init, w_init,
                   path_matrix, matched_maps):
    last_iter = results[n_iter - 1]
    exclusion_list = []
    max_iters = len(last_iter['comp']) + 10  # safety cap: can't need more iters than beads
    iteration_count = 0
    while True:
        min_size = min(len(bead) for bead in last_iter['comp'])
        if min_size > 1:
            break
        if iteration_count >= max_iters:
            import warnings
            warnings.warn(
                "postprocessing: reached iteration cap without eliminating all "
                "singleton beads. Degenerate ring topology suspected. "
                "Returning best result so far.",
                RuntimeWarning, stacklevel=2)
            break
        results_dict, ring_atoms, exclusion_list = path_contraction(
            last_iter, A_init, w_init, ring_atoms,
            matched_maps, path_matrix, exclusion_list)
        last_iter = results_dict.copy()
        iteration_count += 1
    return last_iter


def path_contraction(last_iter, A_init, w_init, ring_beads,
                     matched_maps, path_matrix, exclusion_list):
    results_dict = dict.fromkeys(['A', 'comp'])
    oldA = last_iter['A']
    comp = last_iter['comp']
    w = get_weights(comp, w_init, path_matrix)
    A_weighted = include_weights(oldA, w)
    scores, ties = rank_nodes(A_weighted)
    groups, ring_beads, exclusion_list = lone_atom(
        ties, oldA, A_init, scores, ring_beads,
        matched_maps, comp, exclusion_list)
    results_dict['A'] = new_connectivity(groups, A_init)
    results_dict['comp'] = groups[:]
    return results_dict, ring_beads, exclusion_list


# ═════════════════════════════════════════════════════════════════
#  Main mapping driver
# ═════════════════════════════════════════════════════════════════

def mapping(mol, ring_atoms, matched_maps, n_iter, max_bead_size=3):
    """Run full spectral CG mapping. n_iter and max_bead_size are now CLI-exposed."""
    A_atom = np.asarray(Chem.GetAdjacencyMatrix(mol))
    path_matrix = floyd_warshall(csgraph=A_atom, directed=False)
    w_init = [atom.GetMass() for atom in mol.GetAtoms()]
    ring_beads, comp, A_init = group_rings(
        A_atom, ring_atoms, matched_maps, mol, max_bead_size)

    results = []
    for itr in range(n_iter):
        results_dict, ring_beads, matched_maps = iteration(
            results, itr, A_init, w_init, ring_beads,
            path_matrix, matched_maps, max_bead_size)
        results.append(results_dict)

    results_dict_final = postprocessing(
        results, ring_atoms, n_iter, A_init, w_init, path_matrix, matched_maps)

    ring_beads = []
    for ring in ring_atoms:
        cgring = []
        for atom in ring:
            for i, bead in enumerate(results_dict_final['comp']):
                if atom in bead and i not in cgring:
                    cgring.append(i)
        ring_beads.append(cgring)

    return results_dict_final['A'], results_dict_final['comp'], ring_beads


def parse_bonds_from_itp(itp_path, n_beads):
    """
    Reads the REAL bead-bead connectivity directly from an
    already-generated, KNOWN-GOOD .itp: the [bonds] section (non-ring
    bonds) PLUS the [constraints] section (or, equivalently, the
    "#ifdef min" block -- same pairs, just duplicated with a different
    force constant), which together are the ring bonds. Returns a
    symmetric boolean (n_beads, n_beads) numpy array (0-indexed) -- the
    SAME shape/type that mapping() returns as A_cg.

    WHY THIS EXISTS: mapping() decides connectivity via spectral
    ranking (rank_nodes() -> leading eigenvector of the adjacency
    matrix, np.linalg.eigh). For molecules with EXACT topological
    symmetry (e.g. dendrimers/branched structures with chemically
    identical repeated branches, like QUIT20/QUIT40), some eigenvalues
    become (near-)degenerate, and the eigenvector chosen inside that
    degenerate subspace is not uniquely determined -- different
    numpy/scipy/LAPACK backends (e.g. laptop vs cluster) can pick a
    different valid basis, changing WHICH beads end up bonded even
    though the SAME set of beads (atom groups) is produced. For
    molecules without that exact symmetry this never happens, which is
    why most molecules in the library are unaffected.

    Pass the path to a .itp you already validated (e.g. one generated
    on the cluster and visually checked) and this locks the
    connectivity to that known-good result, regardless of machine.
    """
    A = np.zeros((n_beads, n_beads), dtype=bool)
    section = None
    n_pairs = 0
    # FIX: detect lines that look like they were mangled by the
    # write_bonds()/write_bonds_xtb() {:3d}-field token-merging bug
    # (fixed elsewhere in this file/run_xtb_bonded_2.py -- see the
    # comment in write_bonds()): for a molecule with >=100 beads, an
    # older/unpatched writer could emit e.g. "   81121    1  0.256..."
    # where atoms 81 and 121 fused into one token with no separating
    # space. That token parses as a huge, out-of-range "atom index"
    # (81120 after -1) and was previously just silently skipped here --
    # quietly dropping real bonds from the reference connectivity
    # without any indication why. We still skip such lines (can't
    # recover the original pair from a fused token), but now we count
    # and report them so it's obvious the REFERENCE FILE ITSELF needs
    # to be regenerated with a patched writer, rather than looking like
    # ordinary "connectivity differs" noise from rank_nodes() eigenvector
    # degeneracy.
    n_suspect = 0
    with open(itp_path) as f:
        for raw in f:
            line = raw.split(';', 1)[0].strip()
            if not line:
                continue
            if line.startswith('['):
                name = line.lower().strip('[] ')
                section = name if name in ('bonds', 'constraints') else None
                continue
            if line.startswith('#'):
                # "#ifdef min" duplicates the same pairs as
                # [constraints] with a different K -- either source is
                # fine since we only need connectivity here, not values.
                continue
            if section not in ('bonds', 'constraints'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                i, j = int(parts[0]) - 1, int(parts[1]) - 1
            except ValueError:
                continue
            if 0 <= i < n_beads and 0 <= j < n_beads:
                A[i, j] = True
                A[j, i] = True
                n_pairs += 1
            elif n_beads >= 100 and (i >= n_beads or j >= n_beads):
                n_suspect += 1
    if n_suspect:
        print(f"      WARNING: {itp_path} has {n_suspect} line(s) in "
              f"[bonds]/[constraints] that couldn't be parsed and look "
              f"like the old atom-index token-merging bug (fields "
              f"fused together for bead indices >=100, e.g. '81121' "
              f"instead of '81 121') rather than genuine connectivity "
              f"differences. Those bonds were silently dropped from "
              f"this reference. Regenerate {itp_path} with an "
              f"up-to-date cg_mapper.py (the {{:3d}} write_bonds/"
              f"write_angles/write_dihedrals fields were widened to "
              f"{{:4d}}) and re-validate before trusting it as --from_itp "
              f"reference.")
    if n_pairs == 0:
        raise ValueError(
            f"No [bonds]/[constraints] entries found in {itp_path}")
    return A, n_pairs


# ═════════════════════════════════════════════════════════════════
#  Bead parametrization
# ═════════════════════════════════════════════════════════════════

def get_smarts_matches(mol):
    """
    EXTENDED functional-group dictionary: identifies atoms that belong to
    functional groups which must never be fragmented across different CG
    beads (2 charged groups + 9 neutral groups).
    Priority order (highest first) — a given atom is assigned to the first
    matching group only, so more-specific patterns must come before
    more-general ones.
    Charged groups  → bead type pre-assigned (Qa / Q0)
    Neutral groups  → bead type left as '' so param_bead classifies by ΔG
    """
    # ── 1. Charged groups (pre-assigned bead type) ────────────────
    charged_smarts = {
        'S([O-])(=O)(=O)O':          'Qa',
        'S([O-])(=O)(=O)[C;!$(*F)]': 'Q0',
    }
    # ── 2. Neutral functional groups (bead type assigned later) ───
    # Order matters: MORE SPECIFIC patterns first to prevent a subset
    # pattern from stealing atoms away from a more complete group.
    neutral_smarts_list = [
        # Guanidinium / guanidino  –  N=C(N)N  (4 heavy atoms)
        '[NX3,NX2]~[CX3](~[NX3,NX2])~[NX3,NX2]',
        # Carbamato  OC(=O)N  (4 heavy atoms; must precede ester & amide)
        '[OX2][CX3](=[OX1])[NX3]',
        # Urea  NC(=O)N  (4 heavy atoms; must precede amide)
        '[NX3][CX3](=[OX1])[NX3]',
        # Amide  C(=O)N  (3 heavy atoms)
        '[CX3](=[OX1])[NX3]',
        # Ester  C(=O)O  (3 heavy atoms; O–C=O linkage, not acid)
        '[CX3](=[OX1])[OX2][#6]',
        # Carboxylic acid  C(=O)O  (3 heavy atoms)
        '[CX3](=[OX1])[OX2H1]',
        # Nitrile  C#N  (2 heavy atoms)
        '[CX2]#[NX1]',
        # Imine / Schiff base  C=N  (2 heavy atoms)
        '[CX3,CX2]=[NX2,NX3]',
        # Isolated alkene  C=C  (2 heavy atoms)
        # Exclude atoms that are already in a ring (handled by group_rings)
        '[CX3;!r]=[CX3;!r]',
    ]

    matched_maps, matched_beads = [], []
    assigned_atoms: set = set()   # tracks atoms already locked into a group

    # ── Charged groups first ──────────────────────────────────────
    for smarts, btype in charged_smarts.items():
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            match_set = set(match)
            if match_set & assigned_atoms:
                continue          # overlap — skip to avoid double-assignment
            matched_maps.append(list(match))
            matched_beads.append(btype)
            assigned_atoms |= match_set

    # ── Neutral functional groups ─────────────────────────────────
    for smarts in neutral_smarts_list:
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            match_set = set(match)
            if match_set & assigned_atoms:
                continue          # overlap — skip
            matched_maps.append(list(match))
            matched_beads.append('')  # type determined later by param_bead
            assigned_atoms |= match_set

    return matched_maps, matched_beads


def get_hbonding(mol, beads):
    fdef = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    feats = factory.GetFeaturesForMol(mol)
    h_donor, h_acceptor = [], []
    for feat in feats:
        target = (h_donor    if feat.GetFamily() == "Donor"    else
                  h_acceptor if feat.GetFamily() == "Acceptor" else None)
        if target is None:
            continue
        for i in feat.GetAtomIds():
            for b, bead in enumerate(beads):
                if i in bead:
                    if b not in target:
                        target.append(b)
                    break
    return h_donor, h_acceptor


def get_smi(bead, mol):
    bead_smi = Chem.rdmolfiles.MolFragmentToSmiles(mol, bead)
    ring_size, frag_size = 0, 0
    string_lst = ['c', '\\[nH\\]', '(?<!\\[)n', 'o']
    lowerlist = re.findall(r"(?=(" + '|'.join(string_lst) + r"))", bead_smi)

    if lowerlist:
        frag_size = len(lowerlist)
        if frag_size == 2:
            subs = bead_smi.split(''.join(lowerlist))
            subs = ['({})'.format(s) if s else s for s in subs]
            try:
                bead_smi = 'c1c{}{}{}{}cc1'.format(
                    lowerlist[0], subs[0], lowerlist[1], subs[1])
            except Exception:
                bead_smi = Chem.rdmolfiles.MolFragmentToSmiles(
                    mol, bead, kekuleSmiles=True)
            ring_size = 6
            if not Chem.MolFromSmiles(bead_smi):
                bead_smi = 'c1c{}{}{}{}c1'.format(
                    lowerlist[0], subs[0], lowerlist[1], subs[1])
                ring_size = 5
        elif frag_size == 3:
            split1 = bead_smi.split(''.join(lowerlist[:2]))
            split2 = split1[1].split(lowerlist[2])
            subs = [split1[0], split2[0], split2[1]]
            subs = ['({})'.format(s) if s and s[0] != '(' else s
                    for s in subs]
            try:
                bead_smi = 'c1c{}{}{}{}{}{}c1'.format(
                    lowerlist[0], subs[0], lowerlist[1],
                    subs[1], lowerlist[2], subs[2])
            except Exception:
                bead_smi = Chem.rdmolfiles.MolFragmentToSmiles(
                    mol, bead, kekuleSmiles=True)
            ring_size = 6
            if not Chem.MolFromSmiles(bead_smi):
                bead_smi = 'c1{}{}{}{}{}{}c1'.format(
                    lowerlist[0], subs[0], lowerlist[1],
                    subs[1], lowerlist[2], subs[2])
                ring_size = 5

    if not Chem.MolFromSmiles(bead_smi):
        bead_smi = Chem.rdmolfiles.MolFragmentToSmiles(
            mol, bead, kekuleSmiles=True)
        ring_size, frag_size = 0, 0

    bead_smi = Chem.rdmolfiles.MolToSmiles(Chem.MolFromSmiles(bead_smi))
    return bead_smi, ring_size, frag_size


def get_diffs(alogps, ring_size, frag_size):
    if ring_size == 0:
        delta_Gs = np.array([-8.88, -9.30, -8.81, -3.85, -2.26,
                              2.49,  4.22,  6.93, 10.14, 12.26, 13.74, 14.20])
    elif ring_size - frag_size == 4:
        delta_Gs = np.array([-0.76, -1.99, -1.17,  3.57,  4.96,
                              9.27, 10.58, 13.06, 16.42, 18.05, 19.34, 19.71])
    elif ring_size - frag_size == 3:
        delta_Gs = np.array([-3.21, -4.27, -2.98,  1.81,  3.55,
                              8.06, 10.14, 12.89, 16.43, 18.39, 19.87, 20.52])
    elif ring_size - frag_size == 2:
        delta_Gs = np.array([-5.26, -6.63, -5.47, -0.64,  1.02,
                              5.69,  7.49,  9.96, 13.54, 15.52, 16.86, 17.43])
    else:
        # FIX: raise instead of sys.exit so the module is usable as a library
        # and tests can catch the error cleanly.
        raise ValueError(
            f"No free energy data for ring_size={ring_size}, "
            f"frag_size={frag_size} (ring_size - frag_size="
            f"{ring_size - frag_size}). Expected 0, 2, 3 or 4.")
    return np.abs(delta_Gs - alogps)


def get_alogps(bead_smi, no_http=False):
    """
    Fetch ALOGPS from server with session-level cache.
    Falls back to Wildman-Crippen if --no_http or server unavailable.

    Fixes vs original:
    * Uses HTTPS instead of plain HTTP.
    * SMILES are URL-encoded via requests params= (safe for #, +, [, etc.).
    * Removed redundant `global _ALOGPS_CACHE` declaration.
    """
    if bead_smi in _ALOGPS_CACHE:
        return _ALOGPS_CACHE[bead_smi]

    def _crippen(smi):
        logK = rdMolDescriptors.CalcCrippenDescriptors(
            Chem.MolFromSmiles(smi))[0]
        return logK * 5.74

    if no_http:
        result = _crippen(bead_smi)
        _ALOGPS_CACHE[bead_smi] = result
        return result

    try:
        resp = requests.get(
            'https://vcclab.org/web/alogps/calc',
            params={'SMILES': bead_smi},   # FIX: proper URL encoding
            timeout=10)
        text = resp.text
        if 'error' not in text:
            result = float(text.split()[4])
        else:
            print(f"  {bead_smi}: server error — using Wildman-Crippen")
            result = _crippen(bead_smi)
    except Exception:
        print(f"  {bead_smi}: server unreachable — using Wildman-Crippen")
        result = _crippen(bead_smi)

    _ALOGPS_CACHE[bead_smi] = result
    return result


def param_bead(bead, bead_smi, ring_size, frag_size, ring,
               qbead, don, acc, DG_data,
               matched_maps, matched_beads, no_http=False):
    types = ['P5', 'P4', 'P3', 'P2', 'P1',
             'Nda', 'N0', 'C5', 'C4', 'C3', 'C2', 'C1']
    btype = ''
    for m, match in enumerate(matched_maps):
        if sorted(match) == sorted(bead):
            btype = matched_beads[m]

    if btype == '':
        if qbead != 0:
            if acc and don:   btype = 'Qda'
            elif acc:         btype = 'Qa'
            elif don:         btype = 'Qd'
            else:             btype = 'Q0'
        else:
            try:
                alogps = DG_data[bead_smi]
            except KeyError:
                print(f"  {bead_smi} not in fragment list — fetching…")
                alogps = get_alogps(bead_smi, no_http=no_http)

            diffs = get_diffs(alogps, ring_size, frag_size)
            if diffs[5] <= 1.0 and (acc or don):
                if acc and don: btype = 'Nda'
                elif acc:       btype = 'Na'
                elif don:       btype = 'Nd'
            else:
                sort_diffs = np.argsort(diffs)
                idx = sort_diffs[1] if sort_diffs[0] == 5 else sort_diffs[0]
                btype = types[idx]

    if ring or len(bead) <= 3:
        btype = 'S' + btype
    return btype


def get_types(beads, mol, ring_beads, matched_maps, matched_beads,
              no_http=False):
    path = os.path.dirname(os.path.realpath(__file__))
    DG_data = read_DG_data(os.path.join(path, 'fragment_DGs.dat'))
    bead_types, charges, all_smi = [], [], []
    h_donor, h_acceptor = get_hbonding(mol, beads)

    for i, bead in enumerate(beads):
        qbead = sum(mol.GetAtomWithIdx(int(j)).GetFormalCharge() for j in bead)
        charges.append(qbead)
        bead_smi, ring_size, frag_size = get_smi(bead, mol)
        all_smi.append(bead_smi)
        bead_types.append(
            param_bead(bead, bead_smi, ring_size, frag_size,
                       any(i in ring for ring in ring_beads),
                       qbead, i in h_donor, i in h_acceptor,
                       DG_data, matched_maps, matched_beads,
                       no_http=no_http))
    return bead_types, charges, all_smi


# ═════════════════════════════════════════════════════════════════
#  Coordinate helpers
# ═════════════════════════════════════════════════════════════════

def bead_coords(bead, conf, mol):
    coords = np.array([0.0, 0.0, 0.0])
    total = 0.0
    for atom in bead:
        mass = mol.GetAtomWithIdx(int(atom)).GetMass()
        coords += np.array(conf.GetAtomPosition(int(atom))) * mass
        total += mass
    coords /= (total * 10.0)
    return coords


def get_coords(mol, beads):
    conf = mol.GetConformer(0)
    return np.array([bead_coords(bead, conf, mol) for bead in beads])


# ═════════════════════════════════════════════════════════════════
#  Virtual sites
# ═════════════════════════════════════════════════════════════════

def get_virtual_sites(ring, coords, A_cg):
    coords_r = np.array([coords[a] for a in ring])
    com = coords_r.mean(axis=0)
    coords_c = coords_r - com
    I_xx = sum(c[1]**2 + c[2]**2 for c in coords_c)
    I_yy = sum(c[0]**2 + c[2]**2 for c in coords_c)
    I_zz = sum(c[0]**2 + c[1]**2 for c in coords_c)
    I_xy = -sum(c[0]*c[1] for c in coords_c)
    I_xz = -sum(c[0]*c[2] for c in coords_c)
    I_yz = -sum(c[1]*c[2] for c in coords_c)
    I_mat = np.array([[I_xx, I_xy, I_xz],
                      [I_xy, I_yy, I_yz],
                      [I_xz, I_yz, I_zz]])
    # FIX: I_mat is always exactly symmetric (real moment-of-inertia-like
    # tensor built from I_xy==I_yx etc.) -- use eigh(), not eig(). eig()
    # doesn't know the matrix is symmetric, and for a matrix with a
    # (near-)degenerate eigenvalue pair (e.g. a symmetric/planar ring,
    # where I_xx==I_yy) it can return COMPLEX-typed eigenvectors even
    # though the true answer is real (same class of numerical fragility
    # already handled in rank_nodes() via eigh). That complex dtype then
    # silently contaminates coords_p / f1 / f2 / the virtual-site
    # weights, corrupting the written .itp (e.g. a weight rendered as
    # "0.631+0.000j" instead of "0.631"). eigh() guarantees real output
    # for symmetric input, eliminating this failure mode entirely.
    Ivals, Ivecs = np.linalg.eigh(I_mat)
    Isort = np.argsort(Ivals)
    plane_x = Ivecs[:, Isort[0]]
    plane_y = Ivecs[:, Isort[1]]
    coords_p = np.array([[np.dot(plane_x, c), np.dot(plane_y, c)]
                         for c in coords_c])
    if len(ring) <= 3:
        real_sites = list(ring)
        virtual_sites = []
        verts = list(range(len(ring)))
    else:
        hull = ConvexHull(coords_p)
        verts = hull.vertices
        real_sites = [ring[j] for j in verts]
        virtual_sites = [s for s in ring if s not in real_sites]

    for vs in list(virtual_sites):
        bonded = list(np.nonzero(A_cg[vs])[0])
        rvs = coords[vs]
        for b in bonded:
            if b not in ring:
                virtual_sites.remove(vs)
                min_v, closest = 1e9, 0
                for e in range(len(real_sites)):
                    ra = coords[real_sites[e]]
                    rb = coords[real_sites[(e + 1) % len(real_sites)]]
                    rab = rb - ra
                    rav = rvs - ra
                    rproj = ra + (np.dot(rab, rav) / np.dot(rab, rab)) * rab
                    dist = np.linalg.norm(rvs - rproj)
                    if dist < min_v:
                        closest, min_v = e, dist
                real_sites.insert((closest + 1) % len(real_sites), vs)
                break

    vs_weights = {}
    for vs in virtual_sites:
        vs_weights[vs] = construct_vs(ring.index(vs), verts, coords_p, ring)
    return real_sites, vs_weights


def construct_vs(vs, real_sites, coords_p, ring):
    dists = [np.linalg.norm(coords_p[vs] - coords_p[rs]) for rs in real_sites]
    weights = {}
    vx, vy = coords_p[vs]
    if len(real_sites) >= 4:
        closest = np.argsort(dists)[:4]
        vertices = [real_sites[r] for r in range(len(real_sites))
                    if r in closest]
        r1x, r1y = coords_p[vertices[0]]
        r2x, r2y = coords_p[vertices[3]]
        r3x, r3y = coords_p[vertices[1]]
        r4x, r4y = coords_p[vertices[2]]
        tx = r4x + r1x - r3x - r2x
        ty = r4y + r1y - r3y - r2y
        c = (r1y - vy)*(r3x - r1x) - (r1x - vx)*(r3y - r1y)
        b = ((r2y - r1y)*(r3x - r1x) + (r1y - vy)*tx
             - (r2x - r1x)*(r3y - r1y) - (r1x - vx)*ty)
        a = (r2y - r1y)*tx - (r2x - r1x)*ty
        roots = np.roots([a, b, c])
        # BUG FIX: validate root is in [0,1]; warn and clamp if not,
        # instead of silently using roots[0] which breaks GROMACS .itp.
        valid = [f.real for f in roots
                 if np.isreal(f) and (np.isclose(f.real, 0.) or
                                      np.isclose(f.real, 1.) or
                                      0. < f.real < 1.)]
        if valid:
            f1 = float(valid[0])
        else:
            import warnings
            warnings.warn(
                "construct_vs: no root in [0,1] — geometry may be "
                f"non-planar/distorted (roots={roots}). Clamping.",
                RuntimeWarning, stacklevel=2)
            real_roots = [f.real for f in roots if np.isreal(f)]
            f1 = float(np.clip(
                min(real_roots, key=lambda x: min(abs(x), abs(x - 1))),
                0.0, 1.0)) if real_roots else 0.5
        f2 = -((r1x - vx) + f1*(r2x - r1x)) / ((r3x - r1x) + f1*tx)
        weights[ring[vertices[0]]] = (1 - f1)*(1 - f2)
        weights[ring[vertices[3]]] = f1*(1 - f2)
        weights[ring[vertices[1]]] = (1 - f1)*f2
        weights[ring[vertices[2]]] = f1*f2
    elif len(real_sites) == 3:
        vertices = real_sites[:]
        r1x, r1y = coords_p[vertices[0]]
        r2x, r2y = coords_p[vertices[1]]
        r3x, r3y = coords_p[vertices[2]]
        M = np.array([[(r2x-r1x), (r3x-r1x)],
                      [(r2y-r1y), (r3y-r1y)]])
        B = np.array([(vx-r1x), (vy-r1y)])
        P = np.linalg.solve(M, B)
        weights[ring[vertices[1]]] = P[0]
        weights[ring[vertices[2]]] = P[1]
        weights[ring[vertices[0]]] = 1.0 - P[0] - P[1]
    return weights


# ═════════════════════════════════════════════════════════════════
#  Ring bonding
# ═════════════════════════════════════════════════════════════════

def _min_weight_triangulation(coords_r):
    """
    Minimum-weight polygon triangulation (classic O(n^3) DP).

    Given a convex polygon (the "real" beads of a ring, in the order
    returned by ConvexHull), returns the internal diagonals (local
    indices 0..n-1) that minimize the SUM of the physical lengths of
    those diagonals (the rigidity "struts").

    Why this fix: ConvexHull can return the vertex order clockwise or
    counter-clockwise depending on the starting 3D conformer (which in
    turn depends on a random seed). The old fixed-index scheme
    (real[len-1], real[1], ...) implicitly assumed a single traversal
    direction, so in about half the runs it wired up beads that were
    physically far apart (bond lengths of 0.87-0.97 nm, unphysical for
    Martini). This minimum-cost triangulation is purely geometric: it
    doesn't depend on which direction the polygon happens to be
    traversed in, so it always gives the same result (same physical
    diagonals).
    """
    n = len(coords_r)
    if n < 4:
        return []

    def dist(a, b):
        return float(np.linalg.norm(coords_r[a] - coords_r[b]))

    # cost[i][j]: minimum cost (sum of new diagonal lengths) to
    # triangulate the sub-polygon i..j, assuming edge (i,j) already
    # exists (either a ring edge or a previously chosen diagonal).
    cost = [[0.0] * n for _ in range(n)]
    choice = [[-1] * n for _ in range(n)]

    for gap in range(2, n):
        for i in range(n - gap):
            j = i + gap
            best_cost, best_k = math.inf, -1
            for k in range(i + 1, j):
                c = cost[i][k] + cost[k][j]
                if k != i + 1:
                    c += dist(i, k)
                if k != j - 1:
                    c += dist(k, j)
                if c < best_cost:
                    best_cost, best_k = c, k
            cost[i][j] = best_cost
            choice[i][j] = best_k

    diagonals = []

    def backtrack(i, j):
        if j - i < 2:
            return
        k = choice[i][j]
        if k != i + 1:
            diagonals.append((i, k))
        if k != j - 1:
            diagonals.append((k, j))
        backtrack(i, k)
        backtrack(k, j)

    backtrack(0, n - 1)
    return diagonals


def ring_bonding(real, virtual, A_cg, dihedrals, coords):
    for vs in virtual:
        A_cg[vs, :] = 0
        A_cg[:, vs] = 0
    A_cg[real[0], real[-1]] = A_cg[real[-1], real[0]] = 1
    for r in range(len(real) - 1):
        A_cg[real[r], real[r+1]] = A_cg[real[r+1], real[r]] = 1

    n = len(real)
    coords_r = np.array([coords[a] for a in real])
    diagonals = _min_weight_triangulation(coords_r)

    for i, j in diagonals:
        A_cg[real[i], real[j]] = A_cg[real[j], real[i]] = 1
        # dihedral/improper across the strut, using one neighbor from
        # each side within the polygon (same spirit as the original
        # scheme, but now anchored to the geometrically correct
        # diagonal instead of a fixed index position)
        a_prev = real[(i - 1) % n]
        b_next = real[(j + 1) % n]
        dihedrals.append([a_prev, real[i], real[j], b_next])

    return A_cg, dihedrals


def get_masses(bead_types, virtual_sites):
    masses = []
    for b, btype in enumerate(bead_types):
        if btype[0] == 'S':
            masses.append(0.0 if b in virtual_sites else MARTINI_MASS_SMALL)
        else:
            masses.append(MARTINI_MASS_REGULAR)
    return masses


# ═════════════════════════════════════════════════════════════════
#  GROMACS output  (.gro / .itp)
# ═════════════════════════════════════════════════════════════════

def write_gro(mol_name, bead_types, coords0, gro_name):
    with open(gro_name, 'w') as gro:
        gro.write('single molecule of {}\n'.format(mol_name))
        gro.write('{}\n'.format(len(bead_types)))
        for i, (btype, xyz) in enumerate(zip(bead_types, coords0), start=1):
            gro.write('{:5d}{:5}{:>5}{:5d}{:8.3f}{:8.3f}{:8.3f}\n'.format(
                1, mol_name, btype, i, xyz[0], xyz[1], xyz[2]))
        gro.write('5.0 5.0 5.0')


def write_atoms(itp, A_cg, mol_name, bead_types, charges, all_smi,
                coords, ring_beads, beads):
    real, virtual = [], {}
    for ring in ring_beads:
        rs, vs = get_virtual_sites(ring, coords, A_cg)
        virtual.update(vs)
        real.append(rs)
    masses = get_masses(bead_types, virtual)
    itp.write('\n[atoms]\n')
    # FIX: the resnr field ({:5d}, e.g. "    1") was written directly
    # against the following {:>5} mol_name field with NO separating
    # space. Right-justified padding only creates visual separation when
    # the following string is SHORTER than its field width (5 chars) --
    # a resnr of 1 followed by a short default like "MOL" renders fine
    # ("    1  MOL"), but any --mol_name of 5+ characters (e.g. QUIT20,
    # QUIT40) is NOT padded/truncated by {:>5}, so it runs straight into
    # the digit before it: "    1" + "QUIT20" -> "1QUIT20", one fused
    # token. That corrupts both GROMACS's own whitespace-tokenizing
    # parser and any downstream reader (e.g. a .gro/.itp -> CHARMM
    # converter), which then tries int("1QUIT20") and crashes. Same root
    # cause as the {:3d} bond/angle/dihedral index bug fixed elsewhere in
    # this function's siblings, just triggered by mol_name length instead
    # of bead-index magnitude. Explicit single-space separators between
    # every field make this immune to field length regardless of content.
    for b in range(len(bead_types)):
        itp.write('{:5d} {:>5} {:5d} {:>5} {:>5} {:5d} {:>10.3f} {:>10.3f};{}\n'.format(
            b+1, bead_types[b], 1, mol_name, 'CG'+str(b+1),
            b+1, charges[b], masses[b], all_smi[b]))
    return virtual, real


def write_bonds(itp, A_cg, ring_atoms, real, virtual, mol, beads, nconfs,
                 coords0):
    dihedrals = []
    for r, ring in enumerate(ring_atoms):
        A_cg, dihedrals = ring_bonding(real[r], virtual, A_cg, dihedrals,
                                        coords0)
    itp.write('\n[bonds]\n')
    bonds = [list(pair) for pair in np.argwhere(A_cg) if pair[1] > pair[0]]
    denom = max(mol.GetNumConformers(), 1)
    rs = np.zeros(len(bonds))
    coords = np.zeros((len(beads), 3))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = bead_coords(bead, conf, mol)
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
            # FIX: bond[1]+1 was in a {:3d} field. For bead index >= 100
            # (any molecule with >=100 CG beads, e.g. QUIT40) this fills
            # the field with ZERO padding and butts directly against the
            # previous {:5d} field with no separating whitespace -- e.g.
            # "   81" + "121" -> "   81121", which a whitespace-tokenizing
            # parser (GROMACS's own, and our parse_bonds_from_itp) reads
            # as the single bogus atom index 81121 instead of atoms 81
            # and 121, silently corrupting/dropping the bond. Widened to
            # {:4d} so a 3-digit index always keeps a separating space.
            itp.write('{:5d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
                bond[0]+1, bond[1]+1, 1, r, MARTINI_BOND_K))
    if constraints:
        itp.write('\n#ifdef min\n')
        for con, r in zip(constraints, con_rs):
            itp.write('{:5d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
                con[0]+1, con[1]+1, 1, r, MARTINI_BOND_K_MIN))
        itp.write('\n#else\n')
        itp.write('[constraints]\n')
        for con, r in zip(constraints, con_rs):
            itp.write('{:5d}{:4d}{:5d}{:10.3f}\n'.format(
                con[0]+1, con[1]+1, 1, r))
        itp.write('#endif\n')
    return bonds, constraints, dihedrals


def write_angles(itp, bonds, constraints, mol, beads, nconfs):
    angles = []
    for bi in range(len(bonds) - 1):
        for bj in range(bi + 1, len(bonds)):
            shared = np.intersect1d(bonds[bi], bonds[bj])
            if np.size(shared) == 1:
                if bonds[bi] not in constraints or bonds[bj] not in constraints:
                    shared_val = int(shared[0])   # extrae escalar — fix DeprecationWarning
                    x = next(i for i in bonds[bi] if i != shared_val)
                    z = next(i for i in bonds[bj] if i != shared_val)
                    angles.append([x, shared_val, z])
    if not angles:
        return
    itp.write('\n[angles]\n')
    denom = max(mol.GetNumConformers(), 1)
    coords = np.zeros((len(beads), 3))
    thetas = np.zeros(len(angles))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = bead_coords(bead, conf, mol)
        for a, angle in enumerate(angles):
            v1 = coords[angle[0]] - coords[angle[1]]
            v1 /= np.linalg.norm(v1)
            v2 = coords[angle[2]] - coords[angle[1]]
            v2 /= np.linalg.norm(v2)
            thetas[a] += np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))
    thetas = thetas * 180.0 / (np.pi * denom)
    for a, t in zip(angles, thetas):
        # FIX: same {:3d}-field token-merging bug as write_bonds (see
        # comment there) -- widened to {:4d} so bead indices >=100 don't
        # fuse with the neighboring column.
        itp.write('{:5d}{:4d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
            a[0]+1, a[1]+1, a[2]+1, 2, t, MARTINI_ANGLE_K))


def write_dihedrals(itp, dihedrals, mol, beads):
    """Write ring dihedral restraints, averaged over all conformers.

    FIX: original used only coords0 (first conformer). For flexible molecules
    this gives poor values. We now average the dihedral angle over every
    available conformer, consistent with how angles are handled.
    """
    if not dihedrals:
        return
    itp.write('\n[dihedrals]\n')
    denom = max(mol.GetNumConformers(), 1)
    coords = np.zeros((len(beads), 3))

    avg_angles = np.zeros(len(dihedrals))
    for conf in mol.GetConformers():
        for i, bead in enumerate(beads):
            coords[i] = bead_coords(bead, conf, mol)
        for d, dih in enumerate(dihedrals):
            v1 = coords[dih[1]] - coords[dih[0]]
            v2 = coords[dih[2]] - coords[dih[1]]
            v3 = coords[dih[3]] - coords[dih[2]]
            n1 = np.cross(v1, v2)
            n2 = np.cross(v2, v3)
            n1_norm = np.linalg.norm(n1)
            n2_norm = np.linalg.norm(n2)
            if n1_norm < 1e-10 or n2_norm < 1e-10:
                continue  # colinear vectors — skip this conformer
            n1 /= n1_norm
            n2 /= n2_norm
            avg_angles[d] += np.arccos(np.clip(np.dot(n1, n2), -1.0, 1.0))

    avg_angles = avg_angles * 180.0 / (np.pi * denom)
    for dih, angle in zip(dihedrals, avg_angles):
        # FIX: same {:3d}-field token-merging bug as write_bonds.
        itp.write('{:5d}{:4d}{:4d}{:4d}{:5d}{:10.3f}{:10.1f}\n'.format(
            dih[0]+1, dih[1]+1, dih[2]+1, dih[3]+1, 2,
            angle, MARTINI_DIHEDRAL_K))


def write_virtual_sites(itp, virtual_sites, beads):
    itp.write('\n[virtual_sitesn]\n')
    vs_iter = sorted(virtual_sites.keys())
    for vs in vs_iter:
        cs = sorted(virtual_sites[vs].items())
        if len(cs) == 4:
            itp.write(
                '{:5d}{:3d}{:5d}{:7.3f}{:5d}{:7.3f}'
                '{:5d}{:7.3f}{:5d}{:7.3f}\n'.format(
                    vs+1, 3,
                    cs[0][0]+1, cs[0][1], cs[1][0]+1, cs[1][1],
                    cs[2][0]+1, cs[2][1], cs[3][0]+1, cs[3][1]))
        elif len(cs) == 3:
            itp.write(
                '{:5d}{:3d}{:5d}{:7.3f}{:5d}{:7.3f}{:5d}{:7.3f}\n'.format(
                    vs+1, 3,
                    cs[0][0]+1, cs[0][1], cs[1][0]+1, cs[1][1],
                    cs[2][0]+1, cs[2][1]))
    itp.write('\n[exclusions]\n')
    done = []
    for vs in vs_iter:
        excl = str(vs + 1)
        for i in range(len(beads)):
            if i != vs and i not in done:
                excl += ' ' + str(i + 1)
        done.append(vs)
        itp.write(excl + '\n')


def write_itp(mol_name, bead_types, coords0, charges, all_smi,
              A_cg, itp_name, ring_beads, beads, mol, nconfs):
    with open(itp_name, 'w') as itp:
        itp.write('[moleculetype]\n')
        # FIX: use mol_name instead of hardcoded 'MOL' so --mol_name is
        # reflected in the [moleculetype] section of the .itp file.
        itp.write(f'{mol_name}    2\n')
        virtual, real = write_atoms(
            itp, A_cg, mol_name, bead_types, charges, all_smi,
            coords0, ring_beads, beads)
        bonds, constraints, dihedrals = write_bonds(
            itp, A_cg, ring_beads, real, virtual, mol, beads, nconfs,
            coords0)
        write_angles(itp, bonds, constraints, mol, beads, nconfs)
        if dihedrals:
            write_dihedrals(itp, dihedrals, mol, beads)
        if virtual:
            write_virtual_sites(itp, virtual, beads)


# ═════════════════════════════════════════════════════════════════
#  NEW  —  Conformer generation  (5-level fallback + auto-scale)
# ═════════════════════════════════════════════════════════════════

def autoscale_nconfs(nconfs_requested, n_heavy):
    """
    Scale down nconfs for large molecules.
    Formula: max(20, min(requested, 3000 // n_heavy))
      30  atoms →  up to 100 conformers
      90  atoms →  up to  33 conformers
      200 atoms →  up to  15 conformers
    """
    return max(20, min(nconfs_requested, 3000 // max(n_heavy, 1)))


def generate_conformers(mol, nconfs_requested, has_3d):
    """
    If has_3d=True (input from a 3D file), the file's geometry is used
    directly: H atoms are added with coordinates, optimized with UFF, and
    returned. No additional conformers are generated.

    If has_3d=False (SMILES or other 2D format), the 5-level auto-scaled
    strategy is applied.

    Level 1 : ETKDGv3  (standard)
    Level 2 : ETKDGv3  + useRandomCoords + ignoreSmoothingFailures
    Level 3 : ETKDGv2  + useRandomCoords + ignoreSmoothingFailures
    Level 4 : ETKDG    + useRandomCoords + ignoreSmoothingFailures
    Level 5 : ETKDGv3  + randomCoords + no chirality  (×0.1 conformers)
    """
    # ── Fast path: molecule already has 3D geometry ─────────────
    if has_3d:
        print("      Input has 3D geometry — skipping conformer generation.")
        mol_h = Chem.AddHs(mol, addCoords=True)
        try:
            AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=0)
            print(f"      ✓ UFF optimization applied  →  1 conformer")
        except Exception:
            print("      ✓ UFF optimization skipped (no force-field)  →  1 conformer")
        return mol_h
    # ── Full path: generate conformers from 2D/SMILES ───────────
    n_heavy = mol.GetNumAtoms()
    nconfs  = autoscale_nconfs(nconfs_requested, n_heavy)

    if nconfs < nconfs_requested:
        print(f"      Auto-scaled conformers : {nconfs_requested} → {nconfs}"
              f"  ({n_heavy} heavy atoms)")

    seed = random.randint(1, 10000)

    # FIX: has_3d is always False here (early return handles True above),
    # so the conditional inside fresh() was dead code. Simplified.
    def fresh():
        return Chem.AddHs(mol)

    def try_embed(mol_h, params, nc):
        try:
            AllChem.EmbedMultipleConfs(mol_h, numConfs=nc, params=params)
        except Exception:
            pass
        return mol_h.GetNumConformers()

    def optimize_and_return(mol_h, label):
        n = mol_h.GetNumConformers()
        print(f"      ✓ {label}  →  {n} conformer(s)")
        try:
            AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=0)
        except Exception:
            pass
        return mol_h

    # ── Level 1 : ETKDGv3 standard ──────────────────────────────
    mol_h = fresh()
    try:
        p = AllChem.ETKDGv3()
        p.randomSeed  = seed
        p.numThreads  = 0
        if try_embed(mol_h, p, nconfs) > 0:
            return optimize_and_return(mol_h, "ETKDGv3")
    except Exception:
        pass
    print("      Level 1 (ETKDGv3) failed — trying level 2…")

    # ── Level 2 : ETKDGv3 + randomCoords ────────────────────────
    mol_h = fresh()
    try:
        p = AllChem.ETKDGv3()
        p.randomSeed              = seed
        p.numThreads              = 0
        p.useRandomCoords         = True
        p.ignoreSmoothingFailures = True
        if try_embed(mol_h, p, nconfs) > 0:
            return optimize_and_return(mol_h, "ETKDGv3 + randomCoords")
    except Exception:
        pass
    print("      Level 2 (ETKDGv3+randomCoords) failed — trying level 3…")

    # ── Level 3 : ETKDGv2 + randomCoords ────────────────────────
    mol_h = fresh()
    try:
        p = AllChem.ETKDGv2()
        p.randomSeed              = seed
        p.useRandomCoords         = True
        p.ignoreSmoothingFailures = True
        if try_embed(mol_h, p, nconfs) > 0:
            return optimize_and_return(mol_h, "ETKDGv2 + randomCoords")
    except Exception:
        pass
    print("      Level 3 (ETKDGv2+randomCoords) failed — trying level 4…")

    # ── Level 4 : ETKDG basic + randomCoords ────────────────────
    mol_h = fresh()
    try:
        p = AllChem.ETKDG()
        p.randomSeed              = seed
        p.useRandomCoords         = True
        p.ignoreSmoothingFailures = True
        if try_embed(mol_h, p, nconfs) > 0:
            return optimize_and_return(mol_h, "ETKDG + randomCoords")
    except Exception:
        pass
    print("      Level 4 (ETKDG+randomCoords) failed — trying level 5…")

    # ── Level 5 : ETKDGv3 + randomCoords + no chirality ─────────
    mol_h = fresh()
    try:
        p = AllChem.ETKDGv3()
        p.randomSeed              = seed
        p.numThreads              = 0
        p.useRandomCoords         = True
        p.ignoreSmoothingFailures = True
        p.enforceChirality        = False
        nc_min = max(1, nconfs // 10)
        if try_embed(mol_h, p, nc_min) > 0:
            return optimize_and_return(
                mol_h, "ETKDGv3 + randomCoords + no chirality (reduced)")
    except Exception:
        pass

    print("Error: could not generate any conformers after all 5 strategies.")
    sys.exit(1)


# ═════════════════════════════════════════════════════════════════
#  NEW  —  2-D image  (PCA projection + adaptive canvas)
# ═════════════════════════════════════════════════════════════════

# NOTE: matplotlib, rdkit, numpy already imported at module top — no re-import.
import hashlib
import matplotlib.colors as mcolors

# ── Original color palette (per bead type) ────────────────────────────
BEAD_PALETTE = {
    'P1': (0.0, 0.44, 0.75),   # Blue
    'P4': (0.0, 0.60, 0.85),   # Light blue
    'C1': (0.20, 0.63, 0.17),  # Green
    'C3': (0.10, 0.40, 0.10),  # Dark green
    'D1': (0.85, 0.33, 0.10),  # Orange
    'A1': (0.93, 0.69, 0.13),  # Yellow
    'Qa': (0.49, 0.18, 0.56),  # Purple
}

def get_consistent_color(bead_type):
    """Return a fixed color or generate a unique one based on the name (hash)."""
    if bead_type in BEAD_PALETTE:
        return BEAD_PALETTE[bead_type]
    hash_color = hashlib.md5(bead_type.encode()).hexdigest()[:6]
    return tuple(int(hash_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))

# ── Martini 2 polarity scale ────────────────────────────────────────────
# 0.0 = hydrophobic (C1)  →  1.0 = polar/charged (Qda)
_POLARITY_SCORE = {
    'Qda': 1.00, 'SQda': 1.00,
    'Qd':  0.97, 'SQd':  0.97,
    'Qa':  0.94, 'SQa':  0.94,
    'Q0':  0.91, 'SQ0':  0.91,
    'P5':  0.85, 'SP5':  0.85,
    'P4':  0.78, 'SP4':  0.78,
    'P3':  0.71, 'SP3':  0.71,
    'P2':  0.64, 'SP2':  0.64,
    'P1':  0.57, 'SP1':  0.57,
    'Nda': 0.50, 'SNda': 0.50,
    'Nd':  0.46, 'SNd':  0.46,
    'Na':  0.42, 'SNa':  0.42,
    'N0':  0.38, 'SN0':  0.38,
    'C5':  0.30, 'SC5':  0.30,
    'C4':  0.23, 'SC4':  0.23,
    'C3':  0.16, 'SC3':  0.16,
    'C2':  0.09, 'SC2':  0.09,
    'C1':  0.02, 'SC1':  0.02,
}

def get_polarity_score(bead_type):
    """Polarity score in [0,1]; unknown → 0.5."""
    return _POLARITY_SCORE.get(bead_type, 0.5)


def _draw_polarity_panel(ax, unique_types, type_to_color, font_size):
    """
    Draw a panel of horizontal bars sorted by polarity
    (from most polar at top to most hydrophobic at bottom) using the
    molecule's original colors. Each bar includes the numeric score.
    """
    ax.set_title('Polarity scale\n(beads present)', fontsize=font_size,
                 fontweight='bold', pad=4)

    # Sort from most polar (top) to most hydrophobic (bottom)
    sorted_types = sorted(unique_types,
                          key=lambda t: get_polarity_score(t), reverse=True)
    n = len(sorted_types)
    bar_h = 0.65
    y_positions = list(range(n))

    for k, btype in enumerate(sorted_types):
        score = get_polarity_score(btype)
        color = type_to_color[btype]
        y = n - 1 - k  # most polar at top
        ax.barh(y, score, height=bar_h, color=color, alpha=0.80,
                edgecolor='gray', linewidth=0.5)
        # Type label on the left
        ax.text(-0.02, y, btype, ha='right', va='center',
                fontsize=font_size, fontweight='bold')
        # Numeric score at the end of the bar
        ax.text(score + 0.02, y, f'{score:.2f}', ha='left', va='center',
                fontsize=max(5, font_size - 1), color='#444')

    # Class reference lines
    class_bounds = {
        0.895: ('Q', '#8888cc'),   # charged / polar boundary
        0.545: ('P', '#4488cc'),   # polar / N boundary
        0.365: ('N', '#88aa88'),   # N / apolar boundary
    }
    for y_score, (label, lc) in class_bounds.items():
        # Only draw if there are beads on both sides
        below = any(get_polarity_score(t) < y_score for t in sorted_types)
        above = any(get_polarity_score(t) >= y_score for t in sorted_types)
        if below and above:
            ax.axvline(y_score, color=lc, lw=0.8, ls='--', alpha=0.6)

    ax.set_xlim(-0.05, 1.18)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel('Polarity score', fontsize=font_size)
    ax.axvline(0, color='#aaa', lw=0.5)
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)

    # Class annotations along the top margin
    for score_ref, label_text, xpos in [
        (1.00, 'charged (Q)', 0.97),
        (0.71, 'polar (P)',   0.71),
        (0.50, 'interm. (N)', 0.50),
        (0.16, 'apolar (C)',  0.16),
    ]:
        ax.text(xpos, n - 0.1, label_text, ha='center', va='bottom',
                fontsize=max(4, font_size - 2), color='#666', style='italic')


def _is_collapsed_layout(pos, threshold=0.5):
    """
    Returns True if the 2D layout is degenerate — all atoms projected into a
    very small area (e.g. fullerenes / cage molecules collapse to a point).
    """
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    return (max(xs) - min(xs)) < threshold and (max(ys) - min(ys)) < threshold


def _bead_circular_layout(beads, A_cg):
    """
    Fallback layout: arrange beads in a circle, then refine with a few steps
    of a simple spring-like force to spread connected beads apart.
    Returns dict {bead_idx: (x, y)}.
    """
    n = len(beads)
    angles = [2 * math.pi * i / n for i in range(n)]
    pos = {i: (math.cos(a), math.sin(a)) for i, a in enumerate(angles)}

    # Simple spring relaxation (50 iterations)
    for _ in range(50):
        forces = {i: [0.0, 0.0] for i in range(n)}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dx = pos[i][0] - pos[j][0]
                dy = pos[i][1] - pos[j][1]
                d = max((dx**2 + dy**2) ** 0.5, 1e-6)
                # Repulsion
                fr = 0.3 / d**2
                forces[i][0] += fr * dx / d
                forces[i][1] += fr * dy / d
                # Attraction along edges
                if A_cg[i, j]:
                    fa = 0.1 * (d - 0.5)
                    forces[i][0] -= fa * dx / d
                    forces[i][1] -= fa * dy / d
        step = 0.05
        for i in range(n):
            pos[i] = (pos[i][0] + step * forces[i][0],
                      pos[i][1] + step * forces[i][1])
    return pos


def draw_2d_beads(mol_heavy, beads, bead_types, ring_beads, output_path,
                  A_cg=None):
    """
    Draw the 2D molecule with the original colors (palette + hash).
    If RDKit's 2D projection is degenerate (spherical fullerene-like
    molecule), use a circular bead layout instead.
    The legend includes the polarity scale of the present types.
    """
    # ── 2D coords via RDKit ───────────────────────────────────────
    mol2d = Chem.RWMol(mol_heavy)
    AllChem.Compute2DCoords(mol2d)
    conf2d = mol2d.GetConformer()
    n_heavy = mol2d.GetNumAtoms()

    atom_pos = {i: (conf2d.GetAtomPosition(i).x,
                    conf2d.GetAtomPosition(i).y)
                for i in range(n_heavy)}

    # ── Detect collapsed layout → switch to bead-level circular layout ──
    collapsed = _is_collapsed_layout(atom_pos)
    if collapsed:
        # Build a dummy CG adjacency if not passed
        if A_cg is None:
            A_cg = np.zeros((len(beads), len(beads)), dtype=int)
        bead_pos = _bead_circular_layout(beads, A_cg)
        draw_mode = 'beads'
    else:
        draw_mode = 'atoms'

    # ── Adaptive canvas ──────────────────────────────────────────
    n_beads = len(beads)
    scale = max(1.0, (n_beads / 18) ** 0.65)
    fig_w  = min(9 * scale + 4.5, 28)
    fig_h  = min(7 * scale, 18)
    font_atom = max(5, int(11 - n_beads * 0.04))
    font_leg  = max(6, int(12 - n_beads * 0.05))
    lw        = max(0.6, 1.8 - n_beads * 0.015)
    pad_ellip = max(0.30, 0.55 - n_beads * 0.003)
    ALPHA = 0.55

    # ── Colores originales ────────────────────────────────────────
    unique_types = sorted(set(bead_types))
    type_to_color = {t: get_consistent_color(t) for t in unique_types}

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_aspect('equal')
    ax.axis('off')

    if draw_mode == 'atoms':
        # ── Normal mode: atom-level positions ────────────────────
        pos = atom_pos

        for i, bead in enumerate(beads):
            bpos = [pos[a] for a in bead if a in pos]
            if not bpos:
                continue
            xs = [p[0] for p in bpos]
            ys = [p[1] for p in bpos]
            cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
            w = max(max(xs) - min(xs) + pad_ellip, pad_ellip * 1.8)
            h = max(max(ys) - min(ys) + pad_ellip, pad_ellip * 1.8)
            color = type_to_color[bead_types[i]]
            ax.add_patch(Ellipse((cx, cy), w, h,
                                 facecolor=color, alpha=ALPHA,
                                 edgecolor='none', zorder=1))

        # Bonds
        ATOM_HEX = {'O': '#cc2200', 'N': '#0033cc', 'S': '#bb8800',
                    'F': '#009900', 'Cl': '#006600', 'Br': '#882200', 'P': '#cc6600'}
        for bond in mol2d.GetBonds():
            ai, aj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if ai not in pos or aj not in pos:
                continue
            xi, yi = pos[ai]
            xj, yj = pos[aj]
            bt = bond.GetBondTypeAsDouble()
            if bt == 1.5:
                ax.plot([xi, xj], [yi, yj], color='#222', lw=lw, zorder=2)
                ax.plot([xi, xj], [yi, yj], color='#222', lw=lw * 0.4, ls='--', zorder=2)
            elif bt == 2:
                dx, dy = xj - xi, yj - yi
                L = (dx**2 + dy**2) ** 0.5
                if L > 0:
                    nx, ny = -dy / L * 0.06, dx / L * 0.06
                    ax.plot([xi + nx, xj + nx], [yi + ny, yj + ny], color='#222', lw=lw, zorder=2)
                    ax.plot([xi - nx, xj - nx], [yi - ny, yj - ny], color='#222', lw=lw, zorder=2)
            else:
                ax.plot([xi, xj], [yi, yj], color='#222', lw=lw, zorder=2)

        # Atom labels (heteroatoms)
        for idx, atom in enumerate(mol2d.GetAtoms()):
            sym = atom.GetSymbol()
            if sym != 'C' and idx in pos:
                x, y = pos[idx]
                ax.text(x, y, sym, ha='center', va='center',
                        fontsize=font_atom, fontweight='bold',
                        color=ATOM_HEX.get(sym, '#555'), zorder=4,
                        bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.85))

        all_x = [p[0] for p in pos.values()]
        all_y = [p[1] for p in pos.values()]

    else:
        # ── Collapsed mode: draw beads as circles with CG connectivity ──
        ax.set_title('CG bead map  (2D atom layout degenerate — bead graph shown)',
                     fontsize=font_leg, color='#555', pad=6)

        r_bead = max(0.06, 0.18 - n_beads * 0.001)

        # CG bonds first (behind circles)
        if A_cg is not None:
            for i in range(n_beads):
                for j in range(i + 1, n_beads):
                    if A_cg[i, j]:
                        xi, yi = bead_pos[i]
                        xj, yj = bead_pos[j]
                        ax.plot([xi, xj], [yi, yj], color='#888', lw=lw, zorder=1)

        for i, bead in enumerate(beads):
            cx, cy = bead_pos[i]
            color = type_to_color[bead_types[i]]
            circle = plt.Circle((cx, cy), r_bead,
                                 facecolor=color, alpha=0.85,
                                 edgecolor='white', linewidth=1.0, zorder=2)
            ax.add_patch(circle)
            ax.text(cx, cy, bead_types[i], ha='center', va='center',
                    fontsize=max(4, font_atom - 1), fontweight='bold',
                    color='white', zorder=3)

        all_x = [bead_pos[i][0] for i in range(n_beads)]
        all_y = [bead_pos[i][1] for i in range(n_beads)]

    margin = pad_ellip * 3
    ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
    ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

    # ── Legend + polarity scale (inside the box) ──────
    sorted_by_polarity = sorted(unique_types,
                                key=lambda t: get_polarity_score(t), reverse=True)
    polarity_line = 'Polarity:  ' + '  >  '.join(sorted_by_polarity)

    legend_patches = [mpatches.Patch(color=type_to_color[t], alpha=ALPHA, label=t)
                      for t in unique_types]
    ncol = max(1, len(legend_patches) // 15 + 1)
      # ── Legend + polarity scale (separate layout) ───────
    sorted_by_polarity = sorted(
        unique_types,
        key=lambda t: get_polarity_score(t),
        reverse=True
    )

    polarity_line = 'Polarity:  ' + '  >  '.join(sorted_by_polarity)

    legend_patches = [
        mpatches.Patch(
            color=type_to_color[t],
            alpha=ALPHA,
            label=t
        )
        for t in unique_types
    ]

    ncol = max(1, len(legend_patches)//12 + 1)

    leg = ax.legend(
        handles=legend_patches,
        loc='upper left',
        bbox_to_anchor=(1.03,1.0),
        fontsize=font_leg,
        framealpha=0.85,
        edgecolor='gray',
        ncol=ncol,
        title='Bead Types',
        title_fontsize=font_leg,
        borderaxespad=0.
    )

    fig.canvas.draw()

    bbox = leg.get_window_extent().transformed(
        fig.transFigure.inverted()
    )

    polarity_y = bbox.y0 - 0.02

    if polarity_y < 0.05:
        polarity_y = 0.05

    fig.text(
        bbox.x0,
        polarity_y,
        polarity_line,
        fontsize=max(5,font_leg-1),
        va='top',
        ha='left',
        color='#333',
        bbox=dict(
            boxstyle='round,pad=0.4',
            fc='#f7f7f7',
            ec='gray',
            lw=0.7
        )
    )

    plt.subplots_adjust(right=0.72)

    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  2D image saved: {output_path}")


# ═════════════════════════════════════════════════════════════════
#  3-D PDB outputs
# ═════════════════════════════════════════════════════════════════

def write_pdb_allatoms(mol, output_path):
    Chem.MolToPDBFile(mol, output_path, confId=0)
    print(f"  All-atom PDB   : {output_path}")


def write_pdb_cg(mol, beads, bead_types, output_path):
    conf = mol.GetConformer(0)
    lines = [
        "REMARK  Martini CG structure — cg_mapper.py\n",
        "REMARK  Bead XYZ = centre of mass of constituent atoms (Angstrom)\n",
        "REMARK  Superimpose with all-atom PDB: beads overlap atom groups\n",
    ]
    for i, (bead, btype) in enumerate(zip(beads, bead_types)):
        cx = cy = cz = total = 0.0
        for atom_idx in bead:
            atom = mol.GetAtomWithIdx(int(atom_idx))
            mass = atom.GetMass()
            p = conf.GetAtomPosition(int(atom_idx))
            cx += p.x*mass; cy += p.y*mass; cz += p.z*mass
            total += mass
        if total > 0:
            cx /= total; cy /= total; cz /= total
        lines.append(
            "ATOM  {:5d} {:4s} {:3s} {:1s}{:4d}    "
            "{:8.3f}{:8.3f}{:8.3f}  1.00  0.00          {:>2s}\n".format(
                i+1, btype[:4].ljust(4), 'MOL', 'A', 1,
                cx, cy, cz, btype[0]))
    lines.append("END\n")
    with open(output_path, 'w') as f:
        f.writelines(lines)
    print(f"  CG PDB         : {output_path}")


# ═════════════════════════════════════════════════════════════════
#  Bead summary table
# ═════════════════════════════════════════════════════════════════

def print_bead_table(beads, bead_types, all_smi):
    W = 74
    print("\n" + "="*W)
    print("  BEAD MAPPING SUMMARY")
    print("="*W)
    print(f"  {'Bead':>4}  {'Type':<8}  {'SMILES Fragment':<28}  Atom Indices")
    print("-"*W)
    rows = []
    for i, (bead, btype, smi) in enumerate(zip(beads, bead_types, all_smi)):
        smi_disp = (smi[:26]+'..') if len(smi) > 28 else smi
        atom_str = ', '.join(str(a) for a in sorted(bead))
        print(f"  {i+1:>4}  {btype:<8}  {smi_disp:<28}  [{atom_str}]")
        rows.append({'bead': i+1, 'type': btype,
                     'smiles': smi, 'atoms': sorted(bead)})
    print("="*W)
    return rows


# ═════════════════════════════════════════════════════════════════
#  Entry point
# ═════════════════════════════════════════════════════════════════

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Martini CG parameterization — SMILES, SDF, MOL2 or PDB',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Minimal (SMILES, backward-compatible)
  python cg_mapper.py "C1=CC=CC=C1" benzene.gro benzene.itp

  # Full outputs, custom conformers
  python cg_mapper.py molecule.sdf mol.gro mol.itp \\
         --img map.png --pdb_aa aa.pdb --pdb_cg cg.pdb --nconfs 50

  # Large molecule: more iterations, bigger beads, offline, fewer confs
  python cg_mapper.py big.sdf mol.gro mol.itp \\
         --img map.png --pdb_aa aa.pdb --pdb_cg cg.pdb \\
         --nconfs 30 --n_iter 5 --max_bead_size 4 --no_http
        """)

    # ── Positional (backward-compatible) ──────────────────────────
    parser.add_argument('input',
        help='SMILES string OR file path (.sdf, .mol, .mol2, .pdb)')
    parser.add_argument('gro',   help='Output GROMACS .gro file')
    parser.add_argument('itp',   help='Output GROMACS .itp file')

    # ── Optional outputs ──────────────────────────────────────────
    parser.add_argument('--img',    default=None, metavar='FILE',
        help='2-D bead-mapping image (.png) at 300 DPI')
    parser.add_argument('--pdb_aa', default=None, metavar='FILE',
        help='All-atom 3-D structure (.pdb)')
    parser.add_argument('--pdb_cg', default=None, metavar='FILE',
        help='CG 3-D structure (.pdb) — beads at centre of mass')

    # ── Algorithm controls ────────────────────────────────────────
    parser.add_argument('--nconfs', type=int, default=200, metavar='N',
        help=('Conformers for bonded-parameter averaging (default: 200). '
              'Auto-scaled down for large molecules: '
              'effective = max(20, min(N, 3000//n_heavy_atoms))'))
    parser.add_argument('--n_iter', type=int, default=3, metavar='N',
        help=('Spectral mapping iterations (default: 3). '
              'Increase to 4-5 for molecules >100 heavy atoms '
              'to obtain coarser, more stable beads'))
    parser.add_argument('--max_topology_size', type=int, default=3, metavar='N',
        help=('Maximum topological extension per CG bead (default: 3). '
              'Measured as maximum shortest-path distance between atoms'))
    parser.add_argument('--no_http', action='store_true',
        help=('Skip ALOGPS web server entirely; always use '
              'Wildman-Crippen logP (faster, works offline)'))
    parser.add_argument('--mol_name', default='MOL', metavar='NAME',
        help='Molecule name tag in output files (default: MOL)')
    parser.add_argument('--from_itp', default=None, metavar='FILE.itp',
        help=('Locks the bead-bead connectivity (A_cg) to the '
              '[bonds]/[constraints] found in an already-generated, '
              'known-good .itp, INSTEAD of trusting the fresh spectral '
              'mapping() result. Use this for molecules with exact '
              'topological symmetry (dendrimers/branched structures '
              'with repeated identical branches, e.g. QUIT20/QUIT40), '
              'where mapping() can give a different connectivity on '
              'different machines (same beads, different bonds) due to '
              'near-degenerate eigenvalues in rank_nodes(). The number '
              'of beads produced must match exactly the [atoms] count '
              'in this file, or the script stops with an error. Not '
              'needed for most molecules (no exact symmetry -> '
              'mapping() is already deterministic).'))

    args = parser.parse_args()

    mol_name     = args.mol_name
    nconfs_req   = args.nconfs
    n_iter       = args.n_iter
    max_topology_sz  = args.max_topology_size
    no_http      = args.no_http

    # ── Header ────────────────────────────────────────────────────
    SEP = '─' * 54
    print(f"\n{SEP}")
    print("  cg_mapper.py  —  Martini CG Parameterization")
    print(SEP)
    print(f"  Input          : {args.input}")
    print(f"  GRO            : {args.gro}")
    print(f"  ITP            : {args.itp}")
    if args.img:    print(f"  Image          : {args.img}")
    if args.pdb_aa: print(f"  AA  PDB        : {args.pdb_aa}")
    if args.pdb_cg: print(f"  CG  PDB        : {args.pdb_cg}")
    print(f"  Conformers     : {nconfs_req}  (auto-scaled if needed)")
    print(f"  Spectral iters : {n_iter}")
    print(f"  Max topology  : {max_topology_sz} bonds")
    print(f"  ALOGPS server  : {'disabled (--no_http)' if no_http else 'enabled'}")
    print()

    # ── 1. Load ───────────────────────────────────────────────────
    print("[1/5] Loading molecule…")
    mol, has_3d = load_molecule(args.input)
    n_heavy = mol.GetNumAtoms()
    print(f"      {n_heavy} heavy atoms  |  "
          f"{'3D geometry from file' if has_3d else 'SMILES — 3D will be generated'}")

    # ── 2. CG mapping ─────────────────────────────────────────────
    print(f"[2/5] Running spectral CG mapping  "
          f"(n_iter={n_iter}, max_topology_size={max_topology_sz})…")
    matched_maps, matched_beads_list = get_smarts_matches(mol)
    ring_atoms = get_ring_atoms(mol)
    A_cg, beads, ring_beads = mapping(
        mol, ring_atoms, matched_maps, n_iter, max_topology_sz)
    print(f"      {len(beads)} CG beads generated")

    if args.from_itp:
        print(f"      Locking connectivity to: {args.from_itp}")
        A_cg_ref, n_pairs = parse_bonds_from_itp(args.from_itp, len(beads))
        n_diff = int(np.sum(A_cg != A_cg_ref)) // 2
        if n_diff:
            print(f"      NOTE: freshly computed connectivity differed "
                  f"from {args.from_itp} in {n_diff} bond(s) -- using "
                  f"the .itp's connectivity ({n_pairs} bead-bead bonds) "
                  f"instead.")
        else:
            print(f"      Connectivity from {args.from_itp} matches the "
                  f"fresh mapping() result ({n_pairs} bonds) -- no "
                  f"discrepancy this time.")
        A_cg = A_cg_ref

    # ── 3. Parametrize ────────────────────────────────────────────
    print("[3/5] Assigning Martini bead types…")
    bead_types, charges, all_smi = get_types(
        beads, mol, ring_beads, matched_maps, matched_beads_list,
        no_http=no_http)
    print_bead_table(beads, bead_types, all_smi)

    # ── 3b. 2-D image — colors already assigned, before the slow step
    if args.img:
        print("\n[3b] Generating 2-D bead-mapping image…")
        draw_2d_beads(mol, beads, bead_types, ring_beads, args.img, A_cg=A_cg)

    # ── 4. Conformer generation (skipped if input already has 3D geometry) ──
    if has_3d:
        print(f"\n[4/5] 3D input detected — using existing geometry (no conformer generation).")
    else:
        print(f"\n[4/5] Generating conformers  (requested: {nconfs_req})…")
    mol_conf = generate_conformers(mol, nconfs_req, has_3d)
    actual   = mol_conf.GetNumConformers()
    coords0  = get_coords(mol_conf, beads)

    # ── 5. Write all outputs ──────────────────────────────────────
    print("\n[5/5] Writing output files…")

    write_gro(mol_name, bead_types, coords0, args.gro)
    print(f"  GRO file       : {args.gro}")

    write_itp(mol_name, bead_types, coords0, charges, all_smi,
              A_cg, args.itp, ring_beads, beads, mol_conf, nconfs_req)
    print(f"  ITP file       : {args.itp}")

    if args.pdb_aa:
        write_pdb_allatoms(mol_conf, args.pdb_aa)

    if args.pdb_cg:
        write_pdb_cg(mol_conf, beads, bead_types, args.pdb_cg)

    print(f"\n{SEP}")
    print("  All done.")
    print(f"{SEP}\n")
