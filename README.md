# NLC-BeadsBank: A Coarse-Grained Topology Library for Nanostructured Lipid Carrier (NLC) Drug Delivery Systems

NLC-BeadsBank is a curated library of **Martini 2** coarse-grained (CG) topologies and parameters for 18 lipids and surfactants used in nanostructured lipid carrier (NLC) formulations. It also provides **CG-Mapper**, the tool used to build the library, which maps new molecules automatically from a SMILES string or a 3D file and derives interaction-specific bonded parameters with xTB. All files are ready for simulations with **NAMD3** (CHARMM format) and can also be used with GROMACS.

---

## Repository contents

| Folder / file | Content |
|---|---|
| `CG_mapper/` | **CG-Mapper** scripts: automatic Martini 2 mapping (`cg_mapper.py`), xTB bonded-parameter derivation (`run_xtb_bonded.py`) and the fragment free-energy table (`fragment_DGs.dat`). The other `.py` files are the readable sources of the embedded engines. |
| `CG_gromac_to_charmm/` | `gro_itp_to_charmm.py`: converts GROMACS `.gro`/`.itp` files into CHARMM/NAMD files (`.pdb`, `.top`, `_bonds.prm`, `_lj.prm`). |
| `CG_NLC-coords/` | CG structures (`.pdb`/`.psf`) of the 18 library molecules. |
| `CG_NLC-topology/` | `NLC_Topology.top`: CHARMM residue topologies of all molecules. |
| `CG_NLC-parameters/` | `NLC_bonds_angles.prm` (bonded parameters, consolidated by bead-type pair) and `martini-all-nonb.prm` (Martini 2.2 non-bonded matrix). |
| `CG_NLC-example/` | Ready-to-run NAMD3 example: a solvated NLC (Gelucire 44/14 + Miglyol 812 + polysorbate 80; 29,995 beads) with minimization and production configuration files. |
| `CG_NLC-resname.pdf` | Residue codes, molecules, commercial excipients and SMILES of the library. |
| `CG-Mapper_User_Guide.pdf` | User guide of CG-Mapper: how it works, requirements and how to run it. |
| `NLC_NAMD3_Worked_Example.pdf` | Step-by-step tutorial to simulate and analyse the NLC example with NAMD3 and VMD. |

## Molecules in the library

| Excipient | Residues |
|---|---|
| Gelucire 44/14 | `MLA`, `DLA`, `TLA` (lauric acid mono-, di- and triglyceride), `P5L` (lauric acid PEG ester) |
| Miglyol 812 | `CAP` (caprylic triglyceride), `NUC` (capric triglyceride) |
| Precirol ATO 5 | `PMT` (palmitic acid), `STA` (stearic acid), `GCL` (glycerol) |
| Labrafac / Labrafac-type glycerides | `LAB1` (C8/C10 diglyceride), `LAB2` (2-hexyldodecanedioic acid monoglyceride) |
| Labrasol | `SOL` (caprylocaproyl polyoxylglyceride) |
| Kolliphor HS15 | `KOL` (PEG-16 12-hydroxystearate) |
| Poloxamer 188 | `POL` (PEG-PPG-PEG block copolymer) |
| Span 80 | `SPA` (sorbitan monooleate) |
| Tween 20 / Tween 80 | `T20`, `T80` (polysorbates) |
| Oleic acid | `OLA` |

## Quick start

**Requirements:** Python ≥ 3.9 with RDKit, NumPy, SciPy, Matplotlib and requests; xTB (only for bonded parameters); NAMD3 and VMD for simulations.

```bash
conda create -n cgmapper -c conda-forge python=3.10 rdkit numpy scipy matplotlib requests xtb
conda activate cgmapper
git clone https://github.com/HumanOsv/NLC_BeadBank.git
```

**Map a new molecule** (from a SMILES string or a 3D file such as PDB/SDF/MOL2):

```bash
cd NLC_BeadBank/CG_mapper
python cg_mapper.py "CCCCCCCCCCCC(=O)OCC(O)CO" MLA.gro MLA.itp --mol_name MLA --img MLA_map.png --xtb no
python cg_mapper.py MLA.pdb MLA.gro MLA.itp --mol_name MLA --img MLA_map.png --xtb no
```

**Derive bonded parameters with xTB and convert to CHARMM/NAMD:**

```bash
python run_xtb_bonded.py "CCCCCCCCCCCC(=O)OCC(O)CO" --mol_name MLA --xtb_time_ps 120 --n_replicas 3 --equilibration_ps 4
python ../CG_gromac_to_charmm/gro_itp_to_charmm.py MLA.gro MLA_xtb.itp MLA --vsite-mode B
```

**Run the NLC example with NAMD3:**

```bash
cd NLC_BeadBank/CG_NLC-example
namd3 config_namd_min.namd +p4 +setcpuaffinity +devices 0 > CG-min.log
namd3 config_namd_run.namd +p4 +setcpuaffinity +devices 0 > CG-min_1.log
```

See `CG-Mapper_User_Guide.pdf` and `NLC_NAMD3_Worked_Example.pdf` for details.

## Citation

If you use NLC-BeadsBank or CG-Mapper, please cite:

> J. Acevedo, O. Yañez, J. O. Morales. *NLC-BeadsBank: A Coarse-Grained Topology Library for Nanostructured Lipid Carrier Drug Delivery Systems.* (in preparation).

## License

Released under the [MIT License](LICENSE).
