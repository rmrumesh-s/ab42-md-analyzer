## **Quick Start & Usage Guide**

### **1\. Launch the Application**

Bash  
python ab42md\_GUI-V6.py

### **2\. Configure System & Trajectory Settings**

At the top **Trajectory & Global Settings** bar:

> 1. **PSF & DCD File(s):** Browse and select your .psf topology file and one or more .dcd trajectory files.  
> 2. **Output Dir:** Choose the folder where numerical data, plots, and HTML files will be saved (defaults to ./md\_analysis\_out).  
> 3. **Mode:** Select **dimer** or **monomer**. Switching to monomer automatically disables segB, dimer-specific options, and the Contact Analysis tab.  
> 4. **pH, segA, segB, & Frames/ns:** Enter your simulation pH label, segment IDs matching your PSF file, and trajectory saving frequency (frames/ns).  
> 5. **Validate Trajectory:** Click **Validate Trajectory** to confirm total frames, simulation length (ns), protein atom count, and available segids in the log console.

### **3\. Run Analysis Tabs**

> 1. Select any tab from the main notebook and adjust parameters in the left panel.  
> 2. Keep **Unwrap PBC (& Image Dimer)** checked if your simulation was run in a periodic box.  
> 3. Click **Run \<Module\> Analysis**. Calculations run in a background thread so the GUI stays responsive.  
> 4. View progress and summary metrics in the bottom log panel and inspect generated figures in the right canvas.

### **4\. Multi-pH Comparisons & Plot Customization**

> * **Customize Plot:** Click **Customize Plot** above any chart to edit fonts, sizes, titles, and axis labels, or export 300 DPI PNG, PDF, or SVG figures.  
> * **Multi-pH Overlays:** Use the comparison buttons in RMSD, RMSF, ${R}_{g}$, H-Bond, SASA, DSSP, and Contact Analysis tabs to combine saved .dat, .csv, or .npy files across pH conditions.  
> * **Pooled Multi-pH FEL:** In the **PCA / FEL** tab, queue multiple (label, PSF, DCD) systems to project them onto a shared principal component space with optional frame equalization.

## **Output File Structure**

All results are written to your chosen output directory using standardized naming conventions (where \<pH\> formats 7.4 as 7p4):

| Analysis | Data / Metadata Output | Plot / Interactive Output |
| :---- | :---- | :---- |
| **RMSD** | rmsd\_\<mode\>\_pH\<pH\>.dat | rmsd\_\<mode\>\_pH\<pH\>.png |
| **RMSF** | rmsf\_\<mode\>\_pH\<pH\>.dat | rmsf\_\<mode\>\_pH\<pH\>.png |
| **Radius of Gyration** | rg\_\<mode\>\_pH\<pH\>.dat | rg\_\<mode\>\_pH\<pH\>.png |
| **H-Bonds** | hbonds\_pH\<pH\>\_intra\_chainA.csv (chainB / inter) | hbonds\_\<mode\>\_pH\<pH\>.png |
| **SASA** | sasa\_pH\<pH\>.dat | sasa\_plot\_pH\<pH\>.png, sasa\_pH\_comparison.png |
| **DSSP (Direct)** | dssp\_pH\<pH\>\_\<tag\>.csv | dssp\_timeline\_pH\<pH\>\_\<tag\>.png |
| **DSSP (Multi-pH)** | — | dssp\_line\_profiles.png, dssp\_stacked\_bars.png, dssp\_dominant\_heatmap.png |
| **PCA / FEL** | FEL\_\<mode\>\_pH\<pH\>\_pca\_coords.npy, \_fel\_G.npy, \_explained\_var.npy | Interactive 3D FEL & Convergence .html files |
| **Contact Analysis** | contacts\_\<mode\>\_pH\<pH\>\_contacts.npy, \_meta.json | contacts\_\<mode\>\_pH\<pH\>\_heatmap.png, contacts\_pH\_comparison.png |

## **Troubleshooting**

> * **freesasa is not installed:** Run pip install freesasa inside your active environment to enable the SASA tab.  
> * **No Cα atoms found / 0 heavy atoms:** Click **Validate Trajectory** to check the exact segids in your .psf file and ensure segA, segB, and the residue range match.  
> * **Large spikes in Dimer RMSD, ${R}_{g}$, or SASA:** Ensure **Unwrap PBC (& Image Dimer)** is enabled so Chain B is imaged to the nearest periodic copy relative to Chain A.  
> * **GUI font scaling on Linux/HiDPI displays:** The interface defaults to Ubuntu (10 pt). Adjust default\_font inside apply\_modern\_theme() if needed.

## **Citation**

If you use this tool in your research, please cite **MDAnalysis** (and **FreeSASA** if using the SASA module) alongside this repository:

> * Michaud-Agrawal, N., Denning, E. J., Woolf, T. B., & Beckstein, O. (2011). MDAnalysis: A toolkit for the analysis of molecular dynamics simulations. *Journal of Computational Chemistry*, 32(10), 2319–2327.  
> * Gowers, R. J., et al. (2016). MDAnalysis: A Python package for the rapid analysis of molecular dynamics simulations. *Proceedings of the 15th Python in Science Conference*, 98–105.  
> * Mitternacht, S. (2016). FreeSASA: An open source C library for solvent accessible surface area calculations. *F1000Research*, 5, 189\.