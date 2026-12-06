# Aβ42 Molecular Dynamics Trajectory Analysis GUI (V6)

A unified, cross-platform desktop graphical user interface (GUI) built with Python, Tkinter, and **MDAnalysis** for analyzing **Amyloid-β42 (Aβ42)** monomer and homodimer molecular dynamics (MD) trajectories (`PSF` + single or multiple `DCD` files).

It integrates structural stability, flexibility, compactness, hydrogen-bonding, solvent accessibility, secondary structure, free energy landscapes, and inter-chain contact analyses into a single interactive workflow with publication-ready plotting and multi-pH comparison tools.

---

## Key Features

* **Unified Monomer & Dimer Pipeline:** Mode-aware interface that automatically enables or disables dimer-specific controls (such as `segB`, buried interface SASA, inter-chain H-bonds, and the Contact Analysis tab).
* **Multi-DCD Trajectory Support & Validation:** Load a single `.psf` topology with one or multiple `.dcd` trajectory segments, and click **Validate Trajectory** to verify atom counts, total simulation time (ns), and available `segid`s before running analyses.
* **Built-in PBC Handling:** Automatic bond-based periodic boundary condition (PBC) unwrapping, dimer Chain B-to-Chain A minimum-image centering, and PBC-aware distance calculations to prevent jump artifacts.
* **Aβ42 Region Annotation:** Automatic shading and top/side-strip labeling for key Aβ42 functional domains (`N-terminus`: 1–16, `CHC`: 17–21, `Loop/Turn`: 22–29, `C-terminus`: 30–42), plus custom region support.
* **Multi-pH Comparison & Pooled Analysis:** Built-in tools to combine and overlay `.dat`, `.csv`, and `.npy` outputs across pH conditions, as well as pooled multi-pH Free Energy Landscape (FEL) projections.
* **Interactive Plot Customizer & 3D HTML Views:** Adjust font families, sizes, titles, and axis labels directly in the GUI before exporting `300 DPI` PNG/PDF/SVG figures, or launch interactive Plotly 3D FEL and convergence plots in your browser.

### Supported Analysis Modules
1. **RMSD:** Cα Root-Mean-Square Deviation (per-chain, dimer-fitted, and whole-complex) with rolling averages and statistical summaries.
2. **RMSF:** Per-residue Cα Root-Mean-Square Fluctuation with iterative average-structure alignment and region shading.
3. **Radius of Gyration ($R_g$):** Mass-weighted $R_g$ across time (ns) or frames for individual chains and the full dimer complex.
4. **Hydrogen Bond Analysis:** Intra-chain, inter-chain, and total per-residue donor/acceptor occupancy with customizable distance ($D\text{–}A$) and angle ($D\text{–}H\text{–}A$) cutoffs.
5. **SASA (Solvent Accessible Surface Area):** Powered by `freesasa` with customizable atom selections, heavy-atom filtering, rolling averages, and automatic **Buried Interface Area** calculation ($\text{SASA}_A + \text{SASA}_B - \text{SASA}_{\text{total}}$) for dimers.
6. **DSSP (Secondary Structure):** Direct trajectory DSSP calculation (`Whole Complex`, `Chain A`, or `Chain B`) with timeline heatmaps and CSV export, plus multi-pH comparative **Line Profiles**, **Stacked Bars**, and **Dominant Secondary Structure Heatmaps**.
7. **PCA & Free Energy Landscape (FEL):** Mode-aware Principal Component Analysis (Cα Cartesian PCA for dimers; $\sin/\cos$ Ramachandran dihedral PCA for monomers), KDE-based thermodynamic FEL ($G = -k_B T \ln P$), local basin detection, interactive 3D HTML plots, and **Pooled Multi-pH FEL** comparison.
8. **Contact Analysis *(Dimer Only)*:** PBC-aware heavy-atom inter-chain residue–residue contact frequency maps (default `4.5 Å` cutoff) with customizable residue ranges, colormaps, `vmax`, Aβ42/custom region strips, JSON metadata export, and multi-pH matrix comparison (`.npy` / `.csv`).

---

## Prerequisites

* **Operating System:** Linux, macOS, or Windows
* **Python:** Python 3.9 – 3.12
* **GUI Toolkit:** `tkinter` (included with standard Windows/macOS Python installers; on Linux, may require `python3-tk`)
* **Input Files:**
  * Topology file (`.psf`)
  * One or more trajectory files (`.dcd`)
  * Standard protein segment IDs (e.g., `PROA` for monomer; `PROA` and `PROB` for homodimer)

---

## Installation

### Option 1: Using Conda (Recommended)

```bash
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a dedicated environment
conda create -n ab42md python=3.11 -y
conda activate ab42md

# 3. Install scientific dependencies via conda-forge
conda install -c conda-forge mdanalysis numpy scipy scikit-learn matplotlib plotly -y

# 4. Install freesasa (required for SASA tab)
pip install freesasa

### Option 2 :Using pip (Virtual Environment)
# 1. Clone the repository
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install required packages
pip install --upgrade pip
pip install -r requirements.txt

##Linux Users (Ubuntu/Debian): If you encounter ModuleNotFoundError: No module named 'tkinter', install the system Tk package:
sudo apt-get update && sudo apt-get install -y python3-tk
