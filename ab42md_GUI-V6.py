#!/usr/bin/env python3
"""
Aβ42 Molecular Dynamics Trajectory Analysis GUI (V3)
====================================================
Unifies RMSD, RMSF, Rg, H-Bond, SASA, DSSP, PCA/FEL, and Contact Analysis
for Aβ42 monomer and homodimer trajectories (PSF + DCD).
"""

import csv
import json
import os
import re
import threading
import traceback
import warnings
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

import MDAnalysis as mda
from MDAnalysis.analysis import rms
from MDAnalysis.analysis.align import rotation_matrix
from MDAnalysis.lib.distances import distance_array

warnings.filterwarnings("ignore")


# =============================================================================
# SHARED CONSTANTS & HELPERS
# =============================================================================

TAB10 = matplotlib.colormaps["tab10"]

AB42_NAMES = {
    1: "D", 2: "A", 3: "E", 4: "F", 5: "R", 6: "H", 7: "D", 8: "S", 9: "G", 10: "Y",
    11: "E", 12: "V", 13: "H", 14: "H", 15: "Q", 16: "K", 17: "L", 18: "V", 19: "F",
    20: "F", 21: "A", 22: "E", 23: "D", 24: "V", 25: "G", 26: "S", 27: "N", 28: "K",
    29: "G", 30: "A", 31: "I", 32: "I", 33: "G", 34: "L", 35: "M", 36: "V", 37: "G",
    38: "G", 39: "V", 40: "V", 41: "I", 42: "A",
}

AB42_REGIONS_LIST = [
    (1, 16, "#74C69D", "N-terminus"),
    (17, 21, "#3A86FF", "CHC"),
    (22, 29, "#FF6B35", "Loop/Turn"),
    (30, 42, "#E63946", "C-terminus"),
]

AB42_CONTACT_REGIONS = {
    "N-term": (1, 16, "#4C9BE8"),
    "CHC": (17, 21, "#E84C4C"),
    "Turn": (22, 28, "#F0A500"),
    "C-term": (29, 42, "#3CB371"),
}

DSSP_STATES = ["H", "G", "I", "E", "B", "T", "S", "C"]
DSSP_LABELS = {
    "H": "α-Helix", "G": "3₁₀-Helix", "I": "π-Helix", "E": "β-Strand",
    "B": "β-Bridge", "T": "Turn", "S": "Bend", "C": "Coil/Loop",
}
DSSP_COLORS = {
    "H": "#E63946", "G": "#FF6B35", "I": "#FFBE0B", "E": "#3A86FF",
    "B": "#8338EC", "T": "#06D6A0", "S": "#74C69D", "C": "#1A3A6B",
}
COIL_ALIASES = {"-", " ", "", "~"}

POLAR_SEL = "(name N* or name O*)"

FALLBACK_RADII = {
    "H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52,
    "S": 1.80, "P": 1.80, "F": 1.47, "CL": 1.75,
    "BR": 1.85, "I": 1.98, "FE": 1.80, "ZN": 1.39,
    "CA": 2.31, "MG": 1.73, "NA": 2.27, "K": 2.75,
}

try:
    from MDAnalysis.guesser.tables import vdwradii as VDW_TABLE
except ImportError:
    from MDAnalysis.topology.tables import vdwradii as VDW_TABLE


def rolling_xy(x, y, window):
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid"), np.convolve(y, kernel, mode="valid")


def superpose_coords(coords, ref, fit_idx):
    ref_c = ref[fit_idx].mean(axis=0)
    ref_fit = ref[fit_idx] - ref_c
    out = np.empty_like(coords)
    for k, x in enumerate(coords):
        x_c = x[fit_idx].mean(axis=0)
        R, _ = rotation_matrix(x[fit_idx] - x_c, ref_fit)
        out[k] = (x - x_c) @ R.T + ref_c
    return out


def fit_to_average(coords, fit_idx, n_iter=3):
    ref = coords[0]
    for _ in range(n_iter):
        fitted = superpose_coords(coords, ref, fit_idx)
        ref = fitted.mean(axis=0)
    return fitted


def compute_rmsd_series(coords, ref, fit_idx=None, align=True):
    """Compute per-frame RMSD of coords against ref.

    If align=True, superposes using fit_idx (or all atoms if fit_idx is None)
    before computing RMSD over all atoms in coords.
    """
    if align:
        idx = np.arange(coords.shape[1]) if fit_idx is None else fit_idx
        aligned = superpose_coords(coords, ref, idx)
    else:
        aligned = coords
    diff = aligned - ref[np.newaxis, :, :]
    return np.sqrt(np.mean(np.sum(diff * diff, axis=2), axis=1))


def apply_pbc_unwrap_and_image(u, is_dimer, segA, segB, do_unwrap=True, do_image_dimer=True, log_fn=None):
    """Safely unwrap bonded protein chains and image dimer Chain B onto Chain A across PBC."""
    has_box = u.dimensions is not None and len(u.dimensions) >= 3 and np.all(u.dimensions[:3] > 0)
    if not has_box:
        if do_unwrap and log_fn:
            log_fn("[PBC] No valid box dimensions found in trajectory; skipping unwrap/imaging.")
        return

    transforms = []
    if do_unwrap:
        if hasattr(u, "bonds") and len(u.bonds) > 0:
            from MDAnalysis.transformations import unwrap as unwrap_tr
            prot = u.select_atoms("protein")
            if len(prot) > 0:
                transforms.append(unwrap_tr(prot))
        elif log_fn:
            log_fn("[PBC] Topology has no bond information; skipping bond-based unwrap.")

    if is_dimer and do_image_dimer:
        agA = u.select_atoms(f"segid {segA} and protein")
        agB = u.select_atoms(f"segid {segB} and protein")
        if len(agA) > 0 and len(agB) > 0:
            idxA = agA.indices
            idxB = agB.indices

            def _image_dimer(ts):
                dims = ts.dimensions
                if dims is None or len(dims) < 6 or not np.all(dims[:3] > 0):
                    return ts
                pos = ts.positions
                comA = pos[idxA].mean(axis=0)
                comB = pos[idxB].mean(axis=0)
                diff = comB - comA
                if np.allclose(dims[3:6], 90.0, atol=1e-2):
                    L = dims[:3]
                    shift = L * np.round(diff / L)
                else:
                    from MDAnalysis.lib.mdamath import triclinic_vectors
                    box_mat = triclinic_vectors(dims)
                    inv_box = np.linalg.inv(box_mat)
                    frac = diff @ inv_box
                    shift = np.round(frac) @ box_mat
                if np.any(shift != 0.0):
                    pos[idxB] -= shift
                return ts

            transforms.append(_image_dimer)

    if transforms:
        u.trajectory.add_transformations(*transforms)


def shade_ab42_regions(ax, x_coords, residues, show=True, show_labels=True, alpha=0.12, label_y=0.015):
    """Shade Aβ42 functional regions (N-terminus, CHC, Loop/Turn, C-terminus) on an axis."""
    if not show:
        return
    x_arr = np.asarray(x_coords, dtype=float)
    r_arr = np.asarray(residues, dtype=int)
    if len(x_arr) == 0 or len(x_arr) != len(r_arr):
        return
    for r1, r2, color, lbl in AB42_REGIONS_LIST:
        mask = (r_arr >= r1) & (r_arr <= r2)
        if not np.any(mask):
            continue
        xs = x_arr[mask]
        lo, hi = xs.min() - 0.5, xs.max() + 0.5
        ax.axvspan(lo, hi, alpha=alpha, color=color, zorder=0, linewidth=0)
        if show_labels:
            ax.text(
                (lo + hi) / 2.0, label_y, lbl, ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), fontsize=7.5, color=color, fontweight="bold"
            )


def add_top_region_strip(ax, x_segments, residues_per_segment, show=True):
    """Add a colored Aβ42 region strip along the top of a heatmap or bar chart."""
    if not show:
        return
    divider = make_axes_locatable(ax)
    top = divider.append_axes("top", size="5%", pad=0.04)
    xlim = ax.get_xlim()
    top.set_xlim(xlim)
    top.set_ylim(0, 1)
    top.set_xticks([])
    top.set_yticks([])
    for sp in top.spines.values():
        sp.set_visible(False)

    for x_coords, res_ids in zip(x_segments, residues_per_segment):
        x_arr = np.asarray(x_coords, dtype=float)
        r_arr = np.asarray(res_ids, dtype=int)
        for r1, r2, color, lbl in AB42_REGIONS_LIST:
            mask = (r_arr >= r1) & (r_arr <= r2)
            if not np.any(mask):
                continue
            xs = x_arr[mask]
            lo, hi = xs.min() - 0.5, xs.max() + 0.5
            top.axvspan(lo, hi, color=color, alpha=0.88, linewidth=0)
            short_lbl = lbl.replace("-terminus", "").replace("Loop/Turn", "Turn")
            top.text((lo + hi) / 2.0, 0.5, short_lbl, ha="center", va="center",
                     fontsize=6.5, color="white", fontweight="bold")


def parse_optional_int(text, default=None):
    t = text.strip()
    return default if not t else int(t)


def parse_optional_float(text, default=None):
    t = text.strip()
    return default if not t else float(t)

# =============================================================================
# MODERN UI THEME & PLOT CUSTOMIZATION DIALOG
# =============================================================================

def apply_modern_theme(root):
    """Apply a clean, modern flat theme to Tkinter/ttk widgets."""
    style = ttk.Style(root)
    # 'clam' allows full color customization across Windows, macOS, and Linux
    if "clam" in style.theme_names():
        style.theme_use("clam")

    bg_main = "#F4F6F9"
    bg_card = "#FFFFFF"
    fg_text = "#1E293B"
    fg_muted = "#64748B"
    accent = "#2563EB"
    accent_hover = "#1D4ED8"
    border_col = "#CBD5E1"

    root.configure(bg=bg_main)
    default_font = ("Ubuntu", 10)  # or ("Ubuntu Sans", 10)
    bold_font = (default_font[0], default_font[1], "bold")

    style.configure(".", background=bg_main, foreground=fg_text, font=default_font)
    style.configure("TFrame", background=bg_main)
    style.configure("TLabel", background=bg_main, foreground=fg_text)
    # --- Custom Green Checkboxes (no X mark, no blue shading) ---
    def _make_box(fill, border, size=14):
        img = tk.PhotoImage(width=size, height=size)
        img.put(border, to=(0, 0, size, size))
        img.put(fill, to=(1, 1, size - 1, size - 1))
        return img

    img_off = _make_box("#FFFFFF", "#94A3B8")       # Unchecked: white with gray border
    img_off_hover = _make_box("#F1F5F9", "#64748B") # Unchecked hover
    img_on = _make_box("#16A34A", "#15803D")        # Checked: solid green
    img_on_hover = _make_box("#15803D", "#166534")  # Checked hover (darker green)

    # Keep references on root so Python doesn't garbage-collect the images
    root._cb_images = (img_off, img_off_hover, img_on, img_on_hover)

    style.element_create(
        "GreenCheck.indicator",
        "image",
        img_off,
        ("selected", "active", img_on_hover),
        ("selected", img_on),
        ("active", img_off_hover),
        width=20,
        sticky="w",
    )

    style.layout(
        "TCheckbutton",
        [
            (
                "Checkbutton.padding",
                {
                    "sticky": "nswe",
                    "children": [
                        ("GreenCheck.indicator", {"side": "left", "sticky": ""}),
                        ("Checkbutton.label", {"side": "left", "sticky": "nswe"}),
                    ],
                },
            )
        ],
    )

    style.configure(
        "TCheckbutton",
        background=bg_card,
        foreground=fg_text,
        focuscolor=bg_card,
    )
    style.map(
        "TCheckbutton",
        background=[("active", bg_card), ("selected", bg_card)],
        foreground=[("active", fg_text)],
    )

    style.configure("TLabelframe", background=bg_card, bordercolor=border_col, relief="solid", borderwidth=1)
    style.configure("TLabelframe.Label", background=bg_card, foreground=accent, font=bold_font)

    style.configure("TEntry", fieldbackground="#FFFFFF", bordercolor=border_col, padding=4)
    style.configure("TCombobox", fieldbackground="#FFFFFF", bordercolor=border_col, padding=4)

    style.configure(
        "TButton",
        background="#E2E8F0",
        foreground=fg_text,
        borderwidth=0,
        padding=(10, 6),
        font=bold_font,
    )
    style.map("TButton", background=[("active", "#CBD5E1"), ("disabled", "#F1F5F9")],
              foreground=[("disabled", fg_muted)])

    style.configure(
        "Accent.TButton",
        background=accent,
        foreground="#FFFFFF",
        borderwidth=0,
        padding=(10, 6),
        font=bold_font,
    )
    style.map("Accent.TButton", background=[("active", accent_hover), ("disabled", "#93C5FD")])

    style.configure("TNotebook", background=bg_main, borderwidth=0)
    style.configure("TNotebook.Tab", background="#E2E8F0", foreground=fg_muted,
                    padding=(14, 7), font=bold_font, borderwidth=0)
    style.map("TNotebook.Tab",
              background=[("selected", bg_card), ("active", "#CBD5E1")],
              foreground=[("selected", accent)])


class PlotStyleDialog(tk.Toplevel):
    """Popup dialog to customize fonts, titles, and axis labels on the active figure."""

    FONT_FAMILIES = [
        "DejaVu Sans", "Arial", "Helvetica", "Times New Roman",
        "Calibri", "Georgia", "Courier New", "sans-serif", "serif",
    ]

    def __init__(self, parent, fig, canvas):
        super().__init__(parent)
        self.title("Customize Plot (Fonts, Titles & Labels)")
        self.fig = fig
        self.canvas = canvas
        self.resizable(False, False)
        self.transient(parent)

        # Collect main data axes (ignore tiny helper/colorbar strips if possible)
        self.axes_list = [ax for ax in self.fig.axes if ax.get_label() != "<colorbar>"]
        if not self.axes_list:
            messagebox.showinfo("No Plot", "Generate a plot first before customizing.", parent=self)
            self.destroy()
            return

        container = ttk.Frame(self, padding=14)
        container.pack(fill=tk.BOTH, expand=True)

        # --- 1. Font Settings ---
        font_lf = ttk.LabelFrame(container, text="Font Settings", padding=10)
        font_lf.pack(fill=tk.X, pady=(0, 10))

        self.font_family_var = tk.StringVar(value=matplotlib.rcParams.get("font.family", ["DejaVu Sans"])[0])
        self.suptitle_size_var = tk.StringVar(value="13")
        self.title_size_var = tk.StringVar(value="11")
        self.label_size_var = tk.StringVar(value="10")
        self.tick_size_var = tk.StringVar(value="9")
        self.legend_size_var = tk.StringVar(value="8")
        self.bold_titles_var = tk.BooleanVar(value=True)

        fields = [
            ("Font Family:", ttk.Combobox, {"textvariable": self.font_family_var, "values": self.FONT_FAMILIES, "width": 20}),
            ("Main Title Size:", ttk.Entry, {"textvariable": self.suptitle_size_var, "width": 10}),
            ("Subplot Title Size:", ttk.Entry, {"textvariable": self.title_size_var, "width": 10}),
            ("Axis Label Size:", ttk.Entry, {"textvariable": self.label_size_var, "width": 10}),
            ("Tick Label Size:", ttk.Entry, {"textvariable": self.tick_size_var, "width": 10}),
            ("Legend Size:", ttk.Entry, {"textvariable": self.legend_size_var, "width": 10}),
        ]
        for r, (lbl, cls, kw) in enumerate(fields):
            ttk.Label(font_lf, text=lbl).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 10))
            cls(font_lf, **kw).grid(row=r, column=1, sticky="ew", pady=3)

        ttk.Checkbutton(font_lf, text="Bold Titles", variable=self.bold_titles_var).grid(
            row=len(fields), column=0, columnspan=2, sticky="w", pady=(4, 0)
        )

        # --- 2. Main Figure Title ---
        sup_lf = ttk.LabelFrame(container, text="Figure Main Title", padding=10)
        sup_lf.pack(fill=tk.X, pady=(0, 10))

        current_sup = self.fig._suptitle.get_text() if self.fig._suptitle is not None else ""
        self.suptitle_var = tk.StringVar(value=current_sup)
        ttk.Label(sup_lf, text="Suptitle:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        ttk.Entry(sup_lf, textvariable=self.suptitle_var, width=32).grid(row=0, column=1, sticky="ew")

        # --- 3. Per-Subplot Titles & Axis Labels ---
        ax_lf = ttk.LabelFrame(container, text="Subplot Title & Axis Labels", padding=10)
        ax_lf.pack(fill=tk.X, pady=(0, 12))

        ax_names = [f"Subplot {i + 1}: {ax.get_title() or '(untitled)'}" for i, ax in enumerate(self.axes_list)]
        self.ax_select_var = tk.StringVar(value=ax_names[0])
        self.ax_title_var = tk.StringVar()
        self.ax_xlabel_var = tk.StringVar()
        self.ax_ylabel_var = tk.StringVar()

        ttk.Label(ax_lf, text="Select Subplot:").grid(row=0, column=0, sticky="w", pady=3, padx=(0, 10))
        self.ax_combo = ttk.Combobox(ax_lf, textvariable=self.ax_select_var, values=ax_names, state="readonly", width=30)
        self.ax_combo.grid(row=0, column=1, sticky="ew", pady=3)
        self.ax_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_axis_fields())

        ttk.Label(ax_lf, text="Subplot Title:").grid(row=1, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(ax_lf, textvariable=self.ax_title_var, width=32).grid(row=1, column=1, sticky="ew", pady=3)

        ttk.Label(ax_lf, text="X-Axis Label:").grid(row=2, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(ax_lf, textvariable=self.ax_xlabel_var, width=32).grid(row=2, column=1, sticky="ew", pady=3)

        ttk.Label(ax_lf, text="Y-Axis Label:").grid(row=3, column=0, sticky="w", pady=3, padx=(0, 10))
        ttk.Entry(ax_lf, textvariable=self.ax_ylabel_var, width=32).grid(row=3, column=1, sticky="ew", pady=3)

        self._load_axis_fields()

        # --- Action Buttons ---
        btn_row = ttk.Frame(container)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Apply Changes", style="Accent.TButton", command=self.apply_changes).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Save Figure...", command=self.save_figure).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Close", command=self.destroy).pack(side=tk.RIGHT)

    def _current_ax(self):
        idx = self.ax_combo.current()
        return self.axes_list[max(0, idx)]

    def _load_axis_fields(self):
        ax = self._current_ax()
        self.ax_title_var.set(ax.get_title())
        self.ax_xlabel_var.set(ax.get_xlabel())
        self.ax_ylabel_var.set(ax.get_ylabel())

    def apply_changes(self):
        try:
            fam = self.font_family_var.get().strip() or "DejaVu Sans"
            sup_sz = float(self.suptitle_size_var.get())
            ttl_sz = float(self.title_size_var.get())
            lbl_sz = float(self.label_size_var.get())
            tck_sz = float(self.tick_size_var.get())
            leg_sz = float(self.legend_size_var.get())
            weight = "bold" if self.bold_titles_var.get() else "normal"
        except ValueError:
            messagebox.showerror("Invalid Input", "Font sizes must be numbers.", parent=self)
            return

        # Update main suptitle
        sup_text = self.suptitle_var.get()
        if sup_text.strip():
            self.fig.suptitle(sup_text, fontsize=sup_sz, fontweight=weight, fontfamily=fam)
        elif self.fig._suptitle is not None:
            self.fig._suptitle.set_text("")

        # Update selected subplot text
        sel_ax = self._current_ax()
        sel_ax.set_title(self.ax_title_var.get(), fontsize=ttl_sz, fontweight=weight, fontfamily=fam)
        sel_ax.set_xlabel(self.ax_xlabel_var.get(), fontsize=lbl_sz, fontfamily=fam)
        sel_ax.set_ylabel(self.ax_ylabel_var.get(), fontsize=lbl_sz, fontfamily=fam)

        # Apply font family & sizes consistently across all axes in the figure
        for ax in self.fig.axes:
            ax.title.set_fontfamily(fam)
            ax.title.set_fontsize(ttl_sz)
            ax.title.set_fontweight(weight)
            ax.xaxis.label.set_fontfamily(fam)
            ax.xaxis.label.set_fontsize(lbl_sz)
            ax.yaxis.label.set_fontfamily(fam)
            ax.yaxis.label.set_fontsize(lbl_sz)
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontfamily(fam)
                tick.set_fontsize(tck_sz)
            leg = ax.get_legend()
            if leg is not None:
                for text in leg.get_texts():
                    text.set_fontfamily(fam)
                    text.set_fontsize(leg_sz)

        self.fig.tight_layout()
        self.canvas.draw()

    def save_figure(self):
        fp = filedialog.asksaveasfilename(
            parent=self,
            title="Save Customized Plot",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("PDF Document", "*.pdf"), ("SVG Vector", "*.svg")],
        )
        if fp:
            self.fig.savefig(fp, dpi=300, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Figure saved to:\n{fp}", parent=self)
# =============================================================================
# BASE TAB CLASS (LEFT CONTROLS + RIGHT MATPLOTLIB CANVAS)
# =============================================================================

class BaseAnalysisTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.fig = Figure(figsize=(8, 5), dpi=100)

        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Left parameter panel
        self.ctrl_frame = ttk.LabelFrame(paned, text="Parameters", padding=10)
        paned.add(self.ctrl_frame, weight=0)

        # Right plot panel
        self.plot_frame = ttk.Frame(paned)
        paned.add(self.plot_frame, weight=1)

        # Top bar holding Matplotlib's toolbar + the new Customize Plot button
        top_bar = ttk.Frame(self.plot_frame)
        top_bar.pack(side=tk.TOP, fill=tk.X, pady=(0, 4))

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, top_bar, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(
            top_bar,
            text="Customize Plot",
            style="Accent.TButton",
            command=self.open_plot_customizer,
        ).pack(side=tk.RIGHT, padx=(6, 0))

        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._row = 0
        self.build_controls()

    def add_field(self, label, widget_cls, **kwargs):
        ttk.Label(self.ctrl_frame, text=label).grid(
            row=self._row, column=0, sticky="w", pady=3, padx=(0, 6)
        )
        w = widget_cls(self.ctrl_frame, **kwargs)
        w.grid(row=self._row, column=1, sticky="ew", pady=3)
        self._row += 1
        return w

    def add_check(self, text, var):
        cb = ttk.Checkbutton(self.ctrl_frame, text=text, variable=var)
        cb.grid(row=self._row, column=0, columnspan=2, sticky="w", pady=3)
        self._row += 1
        return cb

    def open_plot_customizer(self):
        PlotStyleDialog(self, self.fig, self.canvas)
    
    def add_button(self, text, command, accent=False):
        style = "Accent.TButton" if accent else "TButton"
        btn = ttk.Button(self.ctrl_frame, text=text, command=command, style=style)
        btn.grid(row=self._row, column=0, columnspan=2, sticky="ew", pady=4)
        self._row += 1
        return btn

    def add_separator(self):
        sep = ttk.Separator(self.ctrl_frame, orient=tk.HORIZONTAL)
        sep.grid(row=self._row, column=0, columnspan=2, sticky="ew", pady=6)
        self._row += 1

    def build_controls(self):
        raise NotImplementedError

    def sync_mode(self, mode):
        """Override in subclasses to enable/disable dimer-only controls."""
        pass

    def refresh_canvas(self):
        self.canvas.draw()

    def run_in_thread(self, target):
        def wrapper():
            self.app.set_busy(True)
            try:
                target()
            except Exception as exc:
                self.app.log(f"[ERROR] {exc}\n{traceback.format_exc()}")
                self.app.root.after(0, lambda e=exc: messagebox.showerror("Analysis Error", str(e)))
            finally:
                self.app.set_busy(False)

        threading.Thread(target=wrapper, daemon=True).start()


# =============================================================================
# TAB 1: RMSD
# =============================================================================

class RMSDTab(BaseAnalysisTab):
    def build_controls(self):
        self.fit_var = tk.StringVar(value="chain")
        self.window_var = tk.StringVar(value="50")
        self.unwrap_var = tk.BooleanVar(value=True)
        self.align_var = tk.BooleanVar(value=True)
        self.complex_var = tk.BooleanVar(value=True)

        self.fit_combo = self.add_field(
            "Fit Mode:", ttk.Combobox, textvariable=self.fit_var,
            values=["chain", "dimer"], state="readonly", width=16
        )
        self.add_field("Rolling Window (frames):", ttk.Entry, textvariable=self.window_var, width=16)
        self.add_check("Unwrap PBC (& Image Dimer)", self.unwrap_var)
        self.add_check("Align / Superpose Frames", self.align_var)
        self.complex_cb = self.add_check("Calculate Whole Complex RMSD (Dimer)", self.complex_var)
        self.add_button("Run RMSD Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Combine Multi-pH .dat Files", self.combine_dat_files)

    def sync_mode(self, mode):
        if mode == "monomer":
            self.fit_var.set("chain")
            self.fit_combo.configure(state="disabled")
            self.complex_cb.configure(state="disabled")
        else:
            self.fit_combo.configure(state="readonly")
            self.complex_cb.configure(state="normal")

    def run_analysis(self):
        u, cfg = self.app.load_fresh_universe()
        fit = self.fit_var.get()
        window = int(self.window_var.get())
        is_dimer = cfg["mode"] == "dimer"
        segA, segB = cfg["segA"], cfg["segB"]
        fps = cfg["frames_per_ns"]
        ph = cfg["ph"]
        out_dir = cfg["out_dir"]
        do_unwrap = self.unwrap_var.get()
        do_align = self.align_var.get()
        do_complex = is_dimer and self.complex_var.get()

        # Apply PBC unwrap and dimer chain imaging so dimer/complex RMSD is never corrupted by PBC jumps
        apply_pbc_unwrap_and_image(
            u, is_dimer=is_dimer, segA=segA, segB=segB,
            do_unwrap=do_unwrap, do_image_dimer=do_unwrap, log_fn=self.app.log
        )

        selA_str = f"segid {segA} and protein and name CA"
        ca_A = u.select_atoms(selA_str)
        if len(ca_A) == 0:
            if is_dimer:
                raise ValueError(f"No Cα atoms found for Chain A ({selA_str}). Check segA.")
            ca_A = u.select_atoms("protein and name CA")
        if len(ca_A) == 0:
            raise ValueError(f"No Cα atoms found for Chain A ({selA_str}).")

        self.app.log(
            f"[RMSD] Computing Cα RMSD (mode={cfg['mode']}, fit={fit}, "
            f"unwrap={do_unwrap}, align={do_align}, whole_complex={do_complex})..."
        )

        rmsd_B = None
        rmsd_complex = None

        if not is_dimer:
            frames = np.arange(len(u.trajectory), dtype=int)
            coords_A = np.array([ca_A.positions.astype(np.float64) for _ in u.trajectory])
            rmsd_A = compute_rmsd_series(coords_A, coords_A[0], align=do_align)
        else:
            selB_str = f"segid {segB} and protein and name CA"
            ca_B = u.select_atoms(selB_str)
            if len(ca_B) == 0:
                raise ValueError(f"No Cα atoms found for Chain B ({selB_str}). Check segB.")

            both = ca_A + ca_B
            nA = ca_A.n_atoms
            frames = np.arange(len(u.trajectory), dtype=int)
            coords_both = np.array([both.positions.astype(np.float64) for _ in u.trajectory])
            coords_A = coords_both[:, :nA, :]
            coords_B = coords_both[:, nA:, :]

            if fit == "chain":
                rmsd_A = compute_rmsd_series(coords_A, coords_A[0], align=do_align)
                rmsd_B = compute_rmsd_series(coords_B, coords_B[0], align=do_align)
            else:
                # Fit on whole dimer complex (A+B), then evaluate Chain A and Chain B RMSD
                if do_align:
                    aligned_both = superpose_coords(coords_both, coords_both[0], np.arange(both.n_atoms))
                else:
                    aligned_both = coords_both
                diffA = aligned_both[:, :nA, :] - coords_both[0, :nA, :][np.newaxis, :, :]
                diffB = aligned_both[:, nA:, :] - coords_both[0, nA:, :][np.newaxis, :, :]
                rmsd_A = np.sqrt(np.mean(np.sum(diffA * diffA, axis=2), axis=1))
                rmsd_B = np.sqrt(np.mean(np.sum(diffB * diffB, axis=2), axis=1))

            if do_complex:
                rmsd_complex = compute_rmsd_series(coords_both, coords_both[0], align=do_align)

        time_ns = frames / fps
        ph_tag = ph.replace(".", "p")

        # Save .dat
        if is_dimer and rmsd_complex is not None:
            dat_path = out_dir / f"rmsd_dimer_pH{ph_tag}.dat"
            header = (
                f"pH : {ph}\n"
                f"# Fit mode : {fit} | Unwrap : {do_unwrap} | Align : {do_align}\n"
                f"# Chain A RMSD mean : {rmsd_A.mean():.3f} Å  std : {rmsd_A.std():.3f} Å\n"
                f"# Chain B RMSD mean : {rmsd_B.mean():.3f} Å  std : {rmsd_B.std():.3f} Å\n"
                f"# Complex RMSD mean : {rmsd_complex.mean():.3f} Å  std : {rmsd_complex.std():.3f} Å\n"
                f"# Time(ns)   RMSD_A(Å)   RMSD_B(Å)   RMSD_Complex(Å)"
            )
            np.savetxt(
                dat_path, np.column_stack((time_ns, rmsd_A, rmsd_B, rmsd_complex)),
                fmt=["%.4f", "%.4f", "%.4f", "%.4f"], header=header
            )
        elif is_dimer:
            dat_path = out_dir / f"rmsd_dimer_pH{ph_tag}.dat"
            header = (
                f"pH : {ph}\n"
                f"# Fit mode : {fit} | Unwrap : {do_unwrap} | Align : {do_align}\n"
                f"# Chain A RMSD mean : {rmsd_A.mean():.3f} Å  std : {rmsd_A.std():.3f} Å\n"
                f"# Chain B RMSD mean : {rmsd_B.mean():.3f} Å  std : {rmsd_B.std():.3f} Å\n"
                f"# Time(ns)   RMSD_A(Å)   RMSD_B(Å)"
            )
            np.savetxt(
                dat_path, np.column_stack((time_ns, rmsd_A, rmsd_B)),
                fmt=["%.4f", "%.4f", "%.4f"], header=header
            )
        else:
            dat_path = out_dir / f"rmsd_monomer_pH{ph_tag}.dat"
            header = (
                f"pH : {ph}\n"
                f"# Unwrap : {do_unwrap} | Align : {do_align}\n"
                f"# RMSD mean : {rmsd_A.mean():.3f} Å  std : {rmsd_A.std():.3f} Å\n"
                f"# Time(ns)   RMSD(Å)"
            )
            np.savetxt(
                dat_path, np.column_stack((time_ns, rmsd_A)),
                fmt=["%.4f", "%.4f"], header=header
            )

        self.app.log(f"[RMSD] Saved data -> {dat_path}")
        png_path = out_dir / f"rmsd_{cfg['mode']}_pH{ph_tag}.png"
        self.app.root.after(
            0, lambda: self._plot_single(time_ns, rmsd_A, rmsd_B, rmsd_complex, ph, window, png_path)
        )

    def _plot_single(self, time_ns, rmsd_A, rmsd_B, rmsd_complex, ph, window, png_path):
        self.fig.clear()
        panels = [("Chain A" if rmsd_B is not None else "Monomer", rmsd_A, "#2E86AB")]
        if rmsd_B is not None:
            panels.append(("Chain B", rmsd_B, "#2E86AB"))
        if rmsd_complex is not None:
            panels.append(("Whole Complex", rmsd_complex, "#A23B72"))

        axes = self.fig.subplots(1, len(panels), sharey=True)
        if len(panels) == 1:
            axes = [axes]
        self.fig.suptitle(f"RMSD Evolution – pH {ph}", fontsize=13, fontweight="bold")

        for ax, (label, vals, col) in zip(axes, panels):
            mean_v = float(np.mean(vals))
            ax.plot(time_ns, vals, lw=0.8, color=col, alpha=0.4, label="Raw RMSD")
            if window > 1 and len(vals) >= window:
                ts, ys = rolling_xy(time_ns, vals, window)
                ax.plot(ts, ys, lw=2.0, color=col, label=f"Rolling avg ({window})")
            ax.axhline(mean_v, color="red", ls="--", lw=1.6, label=f"Mean = {mean_v:.2f} Å")
            stats = (f"Min:  {vals.min():.2f} Å\nMax:  {vals.max():.2f} Å\n"
                     f"Mean: {mean_v:.2f} Å\nStd:  {vals.std():.2f} Å")
            ax.text(0.02, 0.98, stats, transform=ax.transAxes, va="top", fontsize=9,
                    family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("RMSD (Å)")
            ax.set_title(label, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=8)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RMSD] Saved plot -> {png_path}")

    def combine_dat_files(self):
        files = filedialog.askopenfilenames(title="Select per-pH RMSD .dat files",
                                            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if not files:
            return
        window = int(self.window_var.get())
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        loaded = []
        for fp in files:
            data = np.loadtxt(fp, comments="#", ndmin=2)
            ph_label = Path(fp).stem
            with open(fp) as f:
                for line in f:
                    if line.startswith("# pH"):
                        ph_label = line.split(":")[-1].strip()
                        break
            loaded.append((data, ph_label))

        min_cols = min(d.shape[1] for d, _ in loaded)
        if min_cols >= 4:
            titles = ["Chain A", "Chain B", "Whole Complex"]
            col_indices = [1, 2, 3]
        elif min_cols >= 3:
            titles = ["Chain A", "Chain B"]
            col_indices = [1, 2]
        else:
            titles = ["Monomer"]
            col_indices = [1]

        self.fig.clear()
        axes = self.fig.subplots(1, len(titles), sharey=True)
        if len(titles) == 1:
            axes = [axes]
        self.fig.suptitle("RMSD Comparison Across pH Conditions", fontsize=13, fontweight="bold")

        for i, (data, ph_label) in enumerate(loaded):
            t = data[:, 0]
            color = TAB10(i % 10)
            for ax, cidx in zip(axes, col_indices):
                vals = data[:, cidx]
                ax.plot(t, vals, color=color, lw=0.7, alpha=0.25)
                lbl = f"pH {ph_label} (mean={vals.mean():.2f} Å)"
                if window > 1 and len(vals) >= window:
                    ts, ys = rolling_xy(t, vals, window)
                    ax.plot(ts, ys, color=color, lw=2.0, label=lbl)
                else:
                    ax.plot(t, vals, color=color, lw=1.8, label=lbl)

        for ax, title in zip(axes, titles):
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel("RMSD (Å)")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=8)

        self.fig.tight_layout()
        out_png = out_dir / "rmsd_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RMSD] Saved multi-pH comparison -> {out_png}")


# =============================================================================
# TAB 2: RMSF
# =============================================================================

class RMSFTab(BaseAnalysisTab):
    def build_controls(self):
        self.fit_var = tk.StringVar(value="chain")
        self.unwrap_var = tk.BooleanVar(value=True)
        self.window_var = tk.StringVar(value="5")
        self.shade_var = tk.BooleanVar(value=True)

        self.fit_combo = self.add_field(
            "Superposition Fit:", ttk.Combobox, textvariable=self.fit_var,
            values=["chain", "dimer", "none"], state="readonly", width=16
        )
        self.add_field("Smoothing (residues):", ttk.Entry, textvariable=self.window_var, width=16)
        self.add_check("Unwrap PBC (& Image Dimer)", self.unwrap_var)
        self.add_check("Shade Aβ42 Regions", self.shade_var)
        self.add_button("Run RMSF Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Combine Multi-pH .dat Files", self.combine_dat_files)

    def sync_mode(self, mode):
        if mode == "monomer":
            if self.fit_var.get() == "dimer":
                self.fit_var.set("chain")
            self.fit_combo.configure(values=["chain", "none"])
        else:
            self.fit_combo.configure(values=["chain", "dimer", "none"])

    def _compute_rmsf(self, coords):
        mean = coords.mean(axis=0)
        return np.sqrt(((coords - mean) ** 2).sum(axis=2).mean(axis=0))

    def run_analysis(self):
        u, cfg = self.app.load_fresh_universe()
        fit = self.fit_var.get()
        unwrap_flag = self.unwrap_var.get()
        window = int(self.window_var.get())
        is_dimer = cfg["mode"] == "dimer"
        segA, segB = cfg["segA"], cfg["segB"]
        ph = cfg["ph"]
        out_dir = cfg["out_dir"]

        if unwrap_flag:
            apply_pbc_unwrap_and_image(
                u, is_dimer=is_dimer, segA=segA, segB=segB,
                do_unwrap=True, do_image_dimer=True, log_fn=self.app.log
            )

        ca_A = u.select_atoms(f"segid {segA} and protein and name CA")
        if ca_A.n_atoms == 0:
            if is_dimer:
                raise ValueError(f"No Cα atoms found for Chain A (segid {segA}).")
            ca_A = u.select_atoms("protein and name CA")
        if ca_A.n_atoms == 0:
            raise ValueError("No Cα atoms found for Chain A.")

        self.app.log(f"[RMSF] Computing Cα RMSF (mode={cfg['mode']}, fit={fit})...")

        if not is_dimer:
            coords = np.array([ca_A.positions.copy() for _ in u.trajectory])
            fitted = coords if fit == "none" else fit_to_average(coords, np.arange(ca_A.n_atoms))
            resA, rmsf_A = ca_A.resids, self._compute_rmsf(fitted)
            resB, rmsf_B = None, None
        else:
            ca_B = u.select_atoms(f"segid {segB} and protein and name CA")
            if ca_B.n_atoms == 0:
                raise ValueError(f"No Cα atoms found for Chain B (segid {segB}).")
            both = ca_A + ca_B
            nA = ca_A.n_atoms
            coords = np.array([both.positions.copy() for _ in u.trajectory])
            if fit == "none":
                fitted = coords
            elif fit == "dimer":
                fitted = fit_to_average(coords, np.arange(both.n_atoms))
            else:
                fitted = np.concatenate([
                    fit_to_average(coords[:, :nA], np.arange(nA)),
                    fit_to_average(coords[:, nA:], np.arange(both.n_atoms - nA)),
                ], axis=1)
            resA, rmsf_A = ca_A.resids, self._compute_rmsf(fitted[:, :nA])
            resB, rmsf_B = ca_B.resids, self._compute_rmsf(fitted[:, nA:])

        ph_tag = ph.replace(".", "p")
        if is_dimer:
            n = min(len(resA), len(resB))
            dat_path = out_dir / f"rmsf_dimer_pH{ph_tag}.dat"
            header = (f"pH : {ph}\n# Fit mode : {fit}\n"
                      f"# Residue   RMSF_A(Å)   RMSF_B(Å)")
            np.savetxt(dat_path, np.column_stack((resA[:n], rmsf_A[:n], rmsf_B[:n])),
                       fmt=["%d", "%.4f", "%.4f"], header=header)
        else:
            dat_path = out_dir / f"rmsf_monomer_pH{ph_tag}.dat"
            header = f"pH : {ph}\n# Fit mode : {fit}\n# Residue   RMSF(Å)"
            np.savetxt(dat_path, np.column_stack((resA, rmsf_A)),
                       fmt=["%d", "%.4f"], header=header)

        self.app.log(f"[RMSF] Saved data -> {dat_path}")
        png_path = out_dir / f"rmsf_{cfg['mode']}_pH{ph_tag}.png"
        self.app.root.after(0, lambda: self._plot_single(resA, rmsf_A, resB, rmsf_B, ph, window, png_path))

    def _plot_single(self, resA, rmsf_A, resB, rmsf_B, ph, window, png_path):
        self.fig.clear()
        chains = [("Monomer", resA, rmsf_A)] if rmsf_B is None else [
            ("Chain A", resA, rmsf_A), ("Chain B", resB, rmsf_B)
        ]
        axes = self.fig.subplots(1, len(chains), sharey=True)
        if len(chains) == 1:
            axes = [axes]
        self.fig.suptitle(f"Per-Residue Cα RMSF – pH {ph}", fontsize=13, fontweight="bold")

        for ax, (label, residues, vals) in zip(axes, chains):
            mean_v = float(np.mean(vals))
            max_i = int(np.argmax(vals))
            ax.plot(residues, vals, lw=0.8, color="#2E86AB", alpha=0.4, label="Raw RMSF")
            if window > 1 and len(vals) >= window:
                rs, ys = rolling_xy(np.asarray(residues, float), vals, window)
                ax.plot(rs, ys, lw=2.0, color="#2E86AB", label=f"Rolling avg ({window} res)")
            ax.axhline(mean_v, color="red", ls="--", lw=1.6, label=f"Mean = {mean_v:.2f} Å")
            stats = (f"Mean: {mean_v:.2f} Å\nStd:  {vals.std():.2f} Å\n"
                     f"Max:  {vals.max():.2f} Å (res {residues[max_i]})")
            ax.text(0.02, 0.98, stats, transform=ax.transAxes, va="top", fontsize=9,
                    family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
            shade_ab42_regions(ax, residues, residues, show=self.shade_var.get())
            ax.set_xlabel("Residue Number")
            ax.set_ylabel("RMSF (Å)")
            ax.set_title(label, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=9)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RMSF] Saved plot -> {png_path}")

    def combine_dat_files(self):
        files = filedialog.askopenfilenames(title="Select per-pH RMSF .dat files",
                                            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if not files:
            return
        window = int(self.window_var.get())
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        self.fig.clear()
        first = np.loadtxt(files[0], comments="#")
        is_dimer = first.ndim == 2 and first.shape[1] >= 3
        axes = self.fig.subplots(1, 2 if is_dimer else 1, sharey=True)
        if not is_dimer:
            axes = [axes]
        self.fig.suptitle("Per-Residue RMSF Comparison Across pH", fontsize=13, fontweight="bold")

        residues = None
        for i, fp in enumerate(files):
            data = np.loadtxt(fp, comments="#")
            residues = data[:, 0].astype(int)
            ph_label = Path(fp).stem
            with open(fp) as f:
                for line in f:
                    if line.startswith("# pH"):
                        ph_label = line.split(":")[-1].strip()
                        break
            color = TAB10(i % 10)
            series = [(axes[0], data[:, 1])]
            if is_dimer:
                series.append((axes[1], data[:, 2]))
            for ax, vals in series:
                ax.plot(residues, vals, color=color, lw=0.7, alpha=0.25)
                lbl = f"pH {ph_label} (mean={vals.mean():.2f} Å)"
                if window > 1 and len(vals) >= window:
                    rs, ys = rolling_xy(residues.astype(float), vals, window)
                    ax.plot(rs, ys, color=color, lw=2.0, label=lbl)
                else:
                    ax.plot(residues, vals, color=color, lw=1.8, label=lbl)

        for ax, title in zip(axes, ["Chain A", "Chain B"] if is_dimer else ["Monomer"]):
            if residues is not None:
                shade_ab42_regions(ax, residues, residues, show=self.shade_var.get())
            ax.set_xlabel("Residue Number")
            ax.set_ylabel("RMSF (Å)")
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=9)

        self.fig.tight_layout()
        out_png = out_dir / "rmsf_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RMSF] Saved multi-pH comparison -> {out_png}")


# =============================================================================
# TAB 3: RADIUS OF GYRATION (RG)
# =============================================================================

class RGTab(BaseAnalysisTab):
    def build_controls(self):
        self.window_var = tk.StringVar(value="0")
        self.unwrap_var = tk.BooleanVar(value=True)
        self.use_time_var = tk.BooleanVar(value=True)
        self.complex_var = tk.BooleanVar(value=True)

        self.add_field("Rolling Window (0=off):", ttk.Entry, textvariable=self.window_var, width=16)
        self.add_check("Unwrap PBC (& Image Dimer)", self.unwrap_var)
        self.add_check("Plot X-axis in Time (ns)", self.use_time_var)
        self.complex_cb = self.add_check("Calculate Whole Complex Rg (Dimer)", self.complex_var)
        self.add_button("Run Rg Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Combine Multi-pH .dat Files", self.combine_dat_files)

    def sync_mode(self, mode):
        if mode == "monomer":
            self.complex_cb.configure(state="disabled")
        else:
            self.complex_cb.configure(state="normal")

    @staticmethod
    def mass_weighted_rg(ag):
        com = ag.center_of_mass()
        return np.sqrt(np.sum((ag.positions - com) ** 2 * ag.masses[:, np.newaxis]) / np.sum(ag.masses))

    def run_analysis(self):
        u, cfg = self.app.load_fresh_universe()
        window = int(self.window_var.get())
        is_dimer = cfg["mode"] == "dimer"
        segA, segB = cfg["segA"], cfg["segB"]
        ph = cfg["ph"]
        out_dir = cfg["out_dir"]
        do_unwrap = self.unwrap_var.get()
        do_complex = is_dimer and self.complex_var.get()

        if do_unwrap:
            apply_pbc_unwrap_and_image(
                u, is_dimer=is_dimer, segA=segA, segB=segB,
                do_unwrap=True, do_image_dimer=True, log_fn=self.app.log
            )

        chain_A = u.select_atoms(f"segid {segA} and protein")
        if len(chain_A) == 0:
            if is_dimer:
                raise ValueError(f"No atoms found for Chain A (segid {segA}). Check segA.")
            chain_A = u.select_atoms("protein")
        if len(chain_A) == 0:
            raise ValueError("No atoms found for Chain A.")

        chain_B = None
        both_chains = None
        if is_dimer:
            chain_B = u.select_atoms(f"segid {segB} and protein")
            if len(chain_B) == 0:
                raise ValueError(f"No atoms found for Chain B (segid {segB}). Check segB.")
            if do_complex:
                both_chains = chain_A + chain_B

        self.app.log(
            f"[RG] Computing mass-weighted Rg ({len(u.trajectory)} frames, "
            f"unwrap={do_unwrap}, whole_complex={do_complex})..."
        )
        frames, rg_A, rg_B, rg_C = [], [], [], []
        for ts in u.trajectory:
            frames.append(ts.frame)
            rg_A.append(self.mass_weighted_rg(chain_A))
            if chain_B is not None:
                rg_B.append(self.mass_weighted_rg(chain_B))
            if both_chains is not None:
                rg_C.append(self.mass_weighted_rg(both_chains))

        frames = np.array(frames)
        rg_A = np.array(rg_A)
        rg_B = np.array(rg_B) if chain_B is not None else None
        rg_C = np.array(rg_C) if both_chains is not None else None

        if self.use_time_var.get():
            x_vals = frames / cfg["frames_per_ns"]
            x_label = "Time (ns)"
        else:
            x_vals = frames
            x_label = "Frame"

        ph_tag = ph.replace(".", "p")
        xcol_name = "Time(ns)" if self.use_time_var.get() else "Frame"
        if is_dimer and rg_C is not None:
            dat_path = out_dir / f"rg_dimer_pH{ph_tag}.dat"
            header = f"pH : {ph}\n# {xcol_name}   Rg_A(Å)   Rg_B(Å)   Rg_Complex(Å)"
            np.savetxt(dat_path, np.column_stack((x_vals, rg_A, rg_B, rg_C)),
                       fmt=["%.4f", "%.4f", "%.4f", "%.4f"], header=header)
        elif is_dimer:
            dat_path = out_dir / f"rg_dimer_pH{ph_tag}.dat"
            header = f"pH : {ph}\n# {xcol_name}   Rg_A(Å)   Rg_B(Å)"
            np.savetxt(dat_path, np.column_stack((x_vals, rg_A, rg_B)),
                       fmt=["%.4f", "%.4f", "%.4f"], header=header)
        else:
            dat_path = out_dir / f"rg_monomer_pH{ph_tag}.dat"
            header = f"pH : {ph}\n# {xcol_name}   Rg(Å)"
            np.savetxt(dat_path, np.column_stack((x_vals, rg_A)),
                       fmt=["%.4f", "%.4f"], header=header)

        self.app.log(f"[RG] Saved data -> {dat_path}")
        png_path = out_dir / f"rg_{cfg['mode']}_pH{ph_tag}.png"
        self.app.root.after(0, lambda: self._plot_single(x_vals, x_label, rg_A, rg_B, rg_C, ph, window, png_path))

    def _plot_single(self, x_vals, x_label, rg_A, rg_B, rg_C, ph, window, png_path):
        self.fig.clear()
        panels = [("Chain A" if rg_B is not None else "Monomer", rg_A, "steelblue")]
        if rg_B is not None:
            panels.append(("Chain B", rg_B, "steelblue"))
        if rg_C is not None:
            panels.append(("Whole Complex", rg_C, "#A23B72"))

        axes = self.fig.subplots(1, len(panels), sharey=True)
        if len(panels) == 1:
            axes = [axes]
        self.fig.suptitle(f"Radius of Gyration – pH {ph}", fontsize=13, fontweight="bold")

        for ax, (label, vals, col) in zip(axes, panels):
            ax.plot(x_vals, vals, color=col, alpha=0.4, lw=0.8, label="Raw Rg")
            if window > 1 and len(vals) >= window:
                xs, ys = rolling_xy(x_vals, vals, window)
                ax.plot(xs, ys, color=col, lw=2.0, label=f"Rolling avg ({window})")
            ax.axhline(vals.mean(), color="tomato", ls="--", lw=1.5, label=f"Mean = {vals.mean():.2f} Å")
            ax.set_xlabel(x_label)
            ax.set_ylabel("Rg (Å)")
            ax.set_title(label, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RG] Saved plot -> {png_path}")

    def combine_dat_files(self):
        files = filedialog.askopenfilenames(title="Select per-pH Rg .dat files",
                                            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if not files:
            return
        window = int(self.window_var.get())
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        loaded = []
        xlabel = "Time (ns)"
        for fp in files:
            data = np.loadtxt(fp, comments="#", ndmin=2)
            ph_label = Path(fp).stem
            with open(fp) as f:
                for line in f:
                    if line.startswith("# pH"):
                        ph_label = line.split(":")[-1].strip()
                    elif line.startswith("#") and "Rg" in line:
                        xlabel = "Time (ns)" if "Time" in line else "Frame"
            loaded.append((data, ph_label))

        min_cols = min(d.shape[1] for d, _ in loaded)
        if min_cols >= 4:
            titles = ["Chain A", "Chain B", "Whole Complex"]
            col_indices = [1, 2, 3]
        elif min_cols >= 3:
            titles = ["Chain A", "Chain B"]
            col_indices = [1, 2]
        else:
            titles = ["Monomer"]
            col_indices = [1]

        self.fig.clear()
        axes = self.fig.subplots(1, len(titles), sharey=True)
        if len(titles) == 1:
            axes = [axes]
        self.fig.suptitle("Radius of Gyration – pH Comparison", fontsize=13, fontweight="bold")

        for i, (data, ph_label) in enumerate(loaded):
            x_col = data[:, 0]
            color = TAB10(i % 10)
            for ax, cidx in zip(axes, col_indices):
                vals = data[:, cidx]
                ax.plot(x_col, vals, alpha=0.3, color=color, lw=0.8)
                lbl = f"pH {ph_label} (mean={vals.mean():.2f} Å)"
                if window > 1 and len(vals) >= window:
                    xs, ys = rolling_xy(x_col, vals, window)
                    ax.plot(xs, ys, color=color, lw=2.0, label=lbl)
                else:
                    ax.plot(x_col, vals, color=color, lw=1.6, label=lbl)

        for ax, title in zip(axes, titles):
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Rg (Å)")
            ax.set_title(title, fontweight="bold")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        self.fig.tight_layout()
        out_png = out_dir / "rg_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[RG] Saved multi-pH comparison -> {out_png}")


# =============================================================================
# TAB 4: H-BOND ANALYSIS
# =============================================================================

class HBondTab(BaseAnalysisTab):
    def build_controls(self):
        self.da_var = tk.StringVar(value="3.5")
        self.angle_var = tk.StringVar(value="150.0")
        self.start_var = tk.StringVar(value="0")
        self.stop_var = tk.StringVar(value="")
        self.step_var = tk.StringVar(value="1")
        self.hsel_var = tk.StringVar(value="")

        self.unwrap_var = tk.BooleanVar(value=True)
        self.intra_var = tk.BooleanVar(value=True)
        self.inter_var = tk.BooleanVar(value=True)
        self.total_hb_var = tk.BooleanVar(value=True)

        self.show_donor_var = tk.BooleanVar(value=True)
        self.show_acceptor_var = tk.BooleanVar(value=True)
        self.show_total_var = tk.BooleanVar(value=True)
        self.shade_var = tk.BooleanVar(value=True)

        self.add_field("D–A Cutoff (Å):", ttk.Entry, textvariable=self.da_var, width=16)
        self.add_field("D–H–A Angle (°):", ttk.Entry, textvariable=self.angle_var, width=16)
        self.add_field("Start Frame:", ttk.Entry, textvariable=self.start_var, width=16)
        self.add_field("Stop Frame (blank=end):", ttk.Entry, textvariable=self.stop_var, width=16)
        self.add_field("Step:", ttk.Entry, textvariable=self.step_var, width=16)
        self.add_field("Hydrogens Sel (opt):", ttk.Entry, textvariable=self.hsel_var, width=16)

        self.add_check("Unwrap PBC (& Image Dimer)", self.unwrap_var)
        self.add_separator()
        self.intra_cb = self.add_check("Intra-chain H-bonds", self.intra_var)
        self.inter_cb = self.add_check("Inter-chain H-bonds (Dimer)", self.inter_var)
        self.total_hb_cb = self.add_check("Total H-bonds (Intra + Inter)", self.total_hb_var)
        self.add_separator()
        self.add_check("Plot Donor Count", self.show_donor_var)
        self.add_check("Plot Acceptor Count", self.show_acceptor_var)
        self.add_check("Plot Total (Donor + Acceptor)", self.show_total_var)
        self.add_check("Shade Aβ42 Regions", self.shade_var)

        self.add_button("Run H-Bond Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Compare Multi-pH CSVs", self.compare_csv_files)

    def sync_mode(self, mode):
        if mode == "monomer":
            self.inter_var.set(False)
            self.inter_cb.configure(state="disabled")
        else:
            self.inter_cb.configure(state="normal")

    def _run_intra(self, u, selection, d_a, angle, start, stop, step, hsel):
        from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
        prot = u.select_atoms(selection)
        if len(prot) == 0:
            raise ValueError(f"Empty selection: {selection}")
        hba = HydrogenBondAnalysis(
            universe=u,
            donors_sel=f"({selection}) and {POLAR_SEL}",
            acceptors_sel=f"({selection}) and {POLAR_SEL}",
            hydrogens_sel=hsel,
            d_a_cutoff=d_a,
            d_h_a_angle_cutoff=angle,
        )
        hba.run(start=start, stop=stop, step=step)
        n_frames = max(hba.n_frames, 1)
        idx_to_res = {a.index: a.residue.resid for a in prot}
        resids = [r.resid for r in prot.residues]
        rmap = {r.resid: r.resname for r in prot.residues}
        dc, ac = {}, {}
        for row in hba.results.hbonds:
            di, ai = int(row[1]), int(row[3])
            if di in idx_to_res:
                dc[idx_to_res[di]] = dc.get(idx_to_res[di], 0) + 1
            if ai in idx_to_res:
                ac[idx_to_res[ai]] = ac.get(idx_to_res[ai], 0) + 1
        avg = {
            r: {
                "resname": rmap.get(r, AB42_NAMES.get(r, "?")),
                "donor_avg": dc.get(r, 0) / n_frames,
                "acceptor_avg": ac.get(r, 0) / n_frames,
                "total_avg": (dc.get(r, 0) + ac.get(r, 0)) / n_frames,
            }
            for r in resids
        }
        return resids, avg

    @staticmethod
    def _combine_avg(resids, avg1, avg2):
        out = {}
        for r in resids:
            o1, o2 = avg1[r], avg2[r]
            out[r] = {
                "resname": o1["resname"],
                "donor_avg": o1["donor_avg"] + o2["donor_avg"],
                "acceptor_avg": o1["acceptor_avg"] + o2["acceptor_avg"],
                "total_avg": o1["total_avg"] + o2["total_avg"],
            }
        return out

    def _export_csv(self, resids, avg, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["residue", "resname", "donor_avg", "acceptor_avg", "total_avg"])
            for r in resids:
                o = avg[r]
                w.writerow([r, o["resname"], f"{o['donor_avg']:.6f}",
                            f"{o['acceptor_avg']:.6f}", f"{o['total_avg']:.6f}"])

    def run_analysis(self):
        from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
        u, cfg = self.app.load_fresh_universe()
        d_a = float(self.da_var.get())
        angle = float(self.angle_var.get())
        start = parse_optional_int(self.start_var.get(), 0)
        stop = parse_optional_int(self.stop_var.get(), None)
        step = parse_optional_int(self.step_var.get(), 1)
        hsel = self.hsel_var.get().strip() or None
        is_dimer = cfg["mode"] == "dimer"
        segA, segB = cfg["segA"], cfg["segB"]
        ph = cfg["ph"]
        ph_tag = ph.replace(".", "p")
        out_dir = cfg["out_dir"]

        want_intra = self.intra_var.get()
        want_inter = is_dimer and self.inter_var.get()
        want_total = self.total_hb_var.get()
        if not (want_intra or want_inter or want_total):
            raise ValueError("Select at least one H-bond type (Intra-chain, Inter-chain, or Total).")

        if self.unwrap_var.get():
            apply_pbc_unwrap_and_image(
                u, is_dimer=is_dimer, segA=segA, segB=segB,
                do_unwrap=True, do_image_dimer=True, log_fn=self.app.log
            )

        selA = f"segid {segA} and protein"
        if len(u.select_atoms(selA)) == 0:
            if is_dimer:
                raise ValueError(f"Empty selection for Chain A ({selA}).")
            selA = "protein"
        selB = f"segid {segB} and protein" if is_dimer else None
        if is_dimer and len(u.select_atoms(selB)) == 0:
            raise ValueError(f"Empty selection for Chain B ({selB}).")

        need_intra = want_intra or want_total
        need_inter = is_dimer and (want_inter or want_total)

        resA = avgA = resB = avgB = None
        if need_intra:
            self.app.log(f"[H-Bond] Analyzing Intra-chain A (d_a<={d_a} Å, angle>={angle}°)...")
            resA, avgA = self._run_intra(u, selA, d_a, angle, start, stop, step, hsel)
            csvA = out_dir / f"hbonds_pH{ph_tag}_intra_chainA.csv"
            self._export_csv(resA, avgA, csvA)
            self.app.log(f"[H-Bond] Saved -> {csvA}")

            if is_dimer:
                self.app.log("[H-Bond] Analyzing Intra-chain B...")
                resB, avgB = self._run_intra(u, selB, d_a, angle, start, stop, step, hsel)
                csvB = out_dir / f"hbonds_pH{ph_tag}_intra_chainB.csv"
                self._export_csv(resB, avgB, csvB)
                self.app.log(f"[H-Bond] Saved -> {csvB}")

        interA = interB = None
        if need_inter:
            self.app.log("[H-Bond] Analyzing Inter-chain H-bonds (A <-> B)...")
            agA, agB = u.select_atoms(selA), u.select_atoms(selB)
            both = f"(({selA}) or ({selB})) and {POLAR_SEL}"
            hba = HydrogenBondAnalysis(
                universe=u, between=[selA, selB],
                donors_sel=both, acceptors_sel=both,
                hydrogens_sel=hsel, d_a_cutoff=d_a, d_h_a_angle_cutoff=angle,
            )
            hba.run(start=start, stop=stop, step=step)
            nf = max(hba.n_frames, 1)
            idxA = {a.index: a.residue.resid for a in agA}
            idxB = {a.index: a.residue.resid for a in agB}
            dA, aA, dB, aB = {}, {}, {}, {}
            for row in hba.results.hbonds:
                di, ai = int(row[1]), int(row[3])
                if di in idxA: dA[idxA[di]] = dA.get(idxA[di], 0) + 1
                if di in idxB: dB[idxB[di]] = dB.get(idxB[di], 0) + 1
                if ai in idxA: aA[idxA[ai]] = aA.get(idxA[ai], 0) + 1
                if ai in idxB: aB[idxB[ai]] = aB.get(idxB[ai], 0) + 1

            resA = [r.resid for r in agA.residues]
            resB = [r.resid for r in agB.residues]
            rmapA = {r.resid: r.resname for r in agA.residues}
            rmapB = {r.resid: r.resname for r in agB.residues}
            interA = {
                r: {"resname": rmapA[r], "donor_avg": dA.get(r, 0) / nf,
                    "acceptor_avg": aA.get(r, 0) / nf,
                    "total_avg": (dA.get(r, 0) + aA.get(r, 0)) / nf}
                for r in resA
            }
            interB = {
                r: {"resname": rmapB[r], "donor_avg": dB.get(r, 0) / nf,
                    "acceptor_avg": aB.get(r, 0) / nf,
                    "total_avg": (dB.get(r, 0) + aB.get(r, 0)) / nf}
                for r in resB
            }
            pA = out_dir / f"hbonds_pH{ph_tag}_inter_chainA.csv"
            pB = out_dir / f"hbonds_pH{ph_tag}_inter_chainB.csv"
            self._export_csv(resA, interA, pA)
            self._export_csv(resB, interB, pB)
            self.app.log(f"[H-Bond] Saved inter-chain -> {pA}, {pB}")

        totA = totB = None
        if want_total:
            if is_dimer:
                totA = self._combine_avg(resA, avgA, interA)
                totB = self._combine_avg(resB, avgB, interB)
                ptA = out_dir / f"hbonds_pH{ph_tag}_total_chainA.csv"
                ptB = out_dir / f"hbonds_pH{ph_tag}_total_chainB.csv"
                self._export_csv(resA, totA, ptA)
                self._export_csv(resB, totB, ptB)
                self.app.log(f"[H-Bond] Saved total (intra+inter) -> {ptA}, {ptB}")
            else:
                totA = avgA

        # Build rows of plots based on user selections
        plot_rows = []
        if want_intra:
            plot_rows.append(("Intra-chain", resA, avgA, resB, avgB))
        if want_inter:
            plot_rows.append(("Inter-chain (A ↔ B)", resA, interA, resB, interB))
        if want_total and (is_dimer or not want_intra):
            lbl = "Total (Intra + Inter)" if is_dimer else "Total (Monomer)"
            plot_rows.append((lbl, resA, totA, resB, totB))

        png_path = out_dir / f"hbonds_pH{ph_tag}_profile.png"
        self.app.root.after(0, lambda: self._plot_profile(plot_rows, is_dimer, ph, png_path))

    def _plot_profile(self, plot_rows, is_dimer, ph, png_path):
        self.fig.clear()
        nrows = len(plot_rows)
        ncols = 2 if is_dimer else 1
        axes = self.fig.subplots(nrows, ncols, squeeze=False, sharey="row")
        self.fig.suptitle(f"Per-Residue Average H-Bond Count – pH {ph}", fontsize=12, fontweight="bold")

        show_d = self.show_donor_var.get()
        show_a = self.show_acceptor_var.get()
        show_t = self.show_total_var.get()
        if not (show_d or show_a or show_t):
            show_t = True

        for r_idx, (scope_lbl, resA, dA, resB, dB) in enumerate(plot_rows):
            chain_items = [("Chain A" if is_dimer else "Monomer", resA, dA)]
            if is_dimer:
                chain_items.append(("Chain B", resB, dB))
            for c_idx, (ch_lbl, resids, avg) in enumerate(chain_items):
                ax = axes[r_idx, c_idx]
                x = np.arange(len(resids))
                if show_d:
                    ax.plot(x, [avg[r]["donor_avg"] for r in resids], lw=1.4, label="Donor", color="#3A86FF")
                if show_a:
                    ax.plot(x, [avg[r]["acceptor_avg"] for r in resids], lw=1.4, label="Acceptor", color="#06D6A0")
                if show_t:
                    ax.plot(x, [avg[r]["total_avg"] for r in resids], lw=2.0, label="Total", color="#E63946")
                shade_ab42_regions(ax, x, resids, show=self.shade_var.get())
                step = max(1, len(resids) // 14)
                ax.set_xticks(x[::step])
                ax.set_xticklabels([f"{resids[i]}" for i in range(0, len(resids), step)], fontsize=8)
                ax.set_xlabel("Residue")
                if c_idx == 0:
                    ax.set_ylabel("Avg H-Bonds / Frame")
                ax.set_title(f"{scope_lbl} — {ch_lbl}", fontsize=10, fontweight="bold")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[H-Bond] Saved plot -> {png_path}")

    def compare_csv_files(self):
        files = filedialog.askopenfilenames(
            title="Select per-pH H-Bond CSV files (e.g., hbonds_pH*_chainA.csv)",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not files:
            return
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        # Choose column based on user checkboxes (default total_avg)
        if self.show_total_var.get():
            col_key, col_lbl = "total_avg", "Total"
        elif self.show_donor_var.get():
            col_key, col_lbl = "donor_avg", "Donor"
        elif self.show_acceptor_var.get():
            col_key, col_lbl = "acceptor_avg", "Acceptor"
        else:
            col_key, col_lbl = "total_avg", "Total"

        self.fig.clear()
        ax = self.fig.subplots(1, 1)
        ax.set_title(f"Per-Residue Average {col_lbl} H-Bonds – pH Comparison", fontweight="bold")

        last_resids = None
        for i, fp in enumerate(files):
            resids, vals = [], []
            with open(fp, newline="") as f:
                for row in csv.DictReader(f):
                    resids.append(int(row["residue"]))
                    vals.append(float(row[col_key]))
            resids = np.array(resids)
            vals = np.array(vals)
            last_resids = resids
            label = Path(fp).stem.replace("hbonds_", "")
            ax.plot(resids, vals, lw=1.8, color=TAB10(i % 10),
                    label=f"{label} (mean={vals.mean():.2f})")

        if last_resids is not None:
            shade_ab42_regions(ax, last_resids, last_resids, show=self.shade_var.get())

        ax.set_xlabel("Residue Number")
        ax.set_ylabel(f"Avg {col_lbl} H-Bonds / Frame")
        ax.grid(True, alpha=0.3, ls="--")
        ax.legend(fontsize=8)
        self.fig.tight_layout()
        out_png = out_dir / "hbonds_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[H-Bond] Saved multi-pH comparison -> {out_png}")


# =============================================================================
# TAB 5: SASA
# =============================================================================

class SASATab(BaseAnalysisTab):
    def build_controls(self):
        self.sel_var = tk.StringVar(value="protein")
        self.window_var = tk.StringVar(value="50")
        self.unwrap_var = tk.BooleanVar(value=True)
        self.interface_var = tk.BooleanVar(value=True)
        self.heavy_var = tk.BooleanVar(value=False)

        self.add_field("Selection:", ttk.Entry, textvariable=self.sel_var, width=18)
        self.add_field("Rolling Window:", ttk.Entry, textvariable=self.window_var, width=18)
        self.add_check("Unwrap PBC (& Image Dimer)", self.unwrap_var)
        self.interface_cb = self.add_check("Compute Buried Interface (Dimer)", self.interface_var)
        self.add_check("Heavy Atoms Only (exclude H*)", self.heavy_var)
        self.add_button("Run SASA Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Compare Multi-pH .dat Files", self.compare_dat_files)

    def sync_mode(self, mode):
        if mode == "monomer":
            self.interface_cb.configure(state="disabled")
        else:
            self.interface_cb.configure(state="normal")

    @staticmethod
    def _atom_radii(ag):
        radii = np.zeros(ag.n_atoms)
        for i, atom in enumerate(ag):
            try:
                elem = atom.element.upper() if atom.element else ""
            except Exception:
                elem = ""
            if not elem:
                letters = re.sub(r"^[^A-Za-z]+", "", atom.name)
                elem = letters[0].upper() if letters else "C"
            radii[i] = VDW_TABLE.get(elem, FALLBACK_RADII.get(elem, 1.70))
        return radii

    def run_analysis(self):
        try:
            import freesasa
        except ImportError:
            raise RuntimeError("freesasa is not installed. Run: pip install freesasa")

        u, cfg = self.app.load_fresh_universe()
        is_dimer = cfg["mode"] == "dimer"

        if self.unwrap_var.get():
            apply_pbc_unwrap_and_image(
                u, is_dimer=is_dimer, segA=cfg["segA"], segB=cfg["segB"],
                do_unwrap=True, do_image_dimer=True, log_fn=self.app.log
            )

        sel_str = self.sel_var.get().strip() + (" and not name H*" if self.heavy_var.get() else "")
        sel = u.select_atoms(sel_str)
        if sel.n_atoms == 0:
            raise ValueError(f"No atoms matched SASA selection '{sel_str}'.")

        radii = self._atom_radii(sel)
        use_if = self.interface_var.get() and is_dimer
        maskA = maskB = None
        if use_if:
            chA = u.select_atoms(f"segid {cfg['segA']}")
            chB = u.select_atoms(f"segid {cfg['segB']}")
            maskA = np.isin(sel.indices, chA.indices)
            maskB = np.isin(sel.indices, chB.indices)
            if maskA.sum() == 0 or maskB.sum() == 0 or not np.all(maskA | maskB):
                self.app.log("[SASA] Selection != Chain A + Chain B; interface calculation disabled.")
                use_if = False

        freesasa.setVerbosity(freesasa.silent)
        self.app.log(
            f"[SASA] Computing SASA for {sel.n_atoms} atoms across {len(u.trajectory)} frames "
            f"(unwrap={self.unwrap_var.get()})..."
        )

        frames, tot, sA, sB = [], [], [], []
        for ts in u.trajectory:
            pos = sel.positions
            frames.append(ts.frame)
            tot.append(freesasa.calcCoord(pos.flatten().tolist(), radii.tolist()).totalArea())
            if use_if:
                sA.append(freesasa.calcCoord(pos[maskA].flatten().tolist(), radii[maskA].tolist()).totalArea())
                sB.append(freesasa.calcCoord(pos[maskB].flatten().tolist(), radii[maskB].tolist()).totalArea())

        time_ns = np.array(frames, dtype=float) / cfg["frames_per_ns"]
        sasa = {"total": np.array(tot)}
        if use_if:
            sasa["A"] = np.array(sA)
            sasa["B"] = np.array(sB)
            sasa["buried"] = sasa["A"] + sasa["B"] - sasa["total"]

        ph = cfg["ph"]
        ph_tag = ph.replace(".", "p")
        out_dir = cfg["out_dir"]
        dat_path = out_dir / f"sasa_pH{ph_tag}.dat"
        cols = [time_ns, sasa["total"]]
        col_names = "Time(ns)   SASA_total(Å²)"
        if "buried" in sasa:
            cols += [sasa["A"], sasa["B"], sasa["buried"]]
            col_names += "   SASA_A(Å²)   SASA_B(Å²)   Buried(Å²)"
        np.savetxt(dat_path, np.column_stack(cols), fmt=["%.4f"] * len(cols),
                   header=f"pH : {ph}\n# {col_names}")
        self.app.log(f"[SASA] Saved data -> {dat_path}")

        window = int(self.window_var.get())
        png_path = out_dir / f"sasa_plot_pH{ph_tag}.png"
        self.app.root.after(0, lambda: self._plot_single(time_ns, sasa, ph, window, png_path))

    def _plot_single(self, time_ns, sasa, ph, window, png_path):
        self.fig.clear()
        panels = [("total", "SASA (Å²)", "Total SASA", "#2E86AB")]
        if "buried" in sasa:
            panels.append(("buried", "Buried Area (Å²)", "Buried Interface Area", "#A23B72"))
        axes = self.fig.subplots(1, len(panels))
        if len(panels) == 1:
            axes = [axes]
        self.fig.suptitle(f"SASA Analysis – pH {ph}", fontsize=13, fontweight="bold")

        for ax, (key, ylabel, title, color) in zip(axes, panels):
            vals = sasa[key]
            mean_v = float(np.mean(vals))
            ax.plot(time_ns, vals, lw=0.8, color=color, alpha=0.4, label="Raw")
            if window > 1 and len(vals) >= window:
                ts, ys = rolling_xy(time_ns, vals, window)
                ax.plot(ts, ys, lw=2.0, color=color, label=f"Rolling avg ({window})")
            ax.axhline(mean_v, color="red", ls="--", lw=1.6, label=f"Mean = {mean_v:.1f} Å²")
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=9)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[SASA] Saved plot -> {png_path}")

    def compare_dat_files(self):
        files = filedialog.askopenfilenames(title="Select per-pH SASA .dat files",
                                            filetypes=[("DAT files", "*.dat"), ("All files", "*.*")])
        if not files:
            return
        window = int(self.window_var.get())
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        loaded = []
        for fp in files:
            data = np.loadtxt(fp, comments="#", ndmin=2)
            ph_label = Path(fp).stem
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    if line.startswith("# pH"):
                        ph_label = line.split(":")[-1].strip()
                        break
            loaded.append((data, ph_label))

        show_buried = all(d.shape[1] >= 5 for d, _ in loaded)
        self.fig.clear()
        axes = self.fig.subplots(1, 2 if show_buried else 1)
        if not show_buried:
            axes = [axes]
        self.fig.suptitle("SASA Comparison Across pH Conditions", fontsize=13, fontweight="bold")

        for i, (data, ph_label) in enumerate(loaded):
            color = TAB10(i % 10)
            t = data[:, 0]
            series = [(axes[0], data[:, 1])]
            if show_buried:
                series.append((axes[1], data[:, 4]))
            for ax, y in series:
                ax.plot(t, y, color=color, lw=0.7, alpha=0.25)
                lbl = f"pH {ph_label} (mean={y.mean():.1f} Å²)"
                if window > 1 and len(y) >= window:
                    ts, ys = rolling_xy(t, y, window)
                    ax.plot(ts, ys, color=color, lw=2.0, label=lbl)
                else:
                    ax.plot(t, y, color=color, lw=1.6, label=lbl)

        for ax, ttl, yl in zip(axes, ["Total SASA", "Buried Interface"], ["SASA (Å²)", "Buried Area (Å²)"]):
            ax.set_xlabel("Time (ns)")
            ax.set_ylabel(yl)
            ax.set_title(ttl, fontweight="bold")
            ax.grid(True, alpha=0.3, ls="--")
            ax.legend(fontsize=9)

        self.fig.tight_layout()
        out_png = out_dir / "sasa_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[SASA] Saved comparison -> {out_png}")


# =============================================================================
# TAB 6: DSSP (DIRECT + CSV-BASED MULTI-pH COMPARATIVE PLOTS)
# =============================================================================

class DSSPTab(BaseAnalysisTab):
    def build_controls(self):
        # ── Section 1: Direct DSSP Computation ───────────────────────────────
        self.chain_sel_var = tk.StringVar(value="Whole Complex")
        self.dssp_step_var = tk.StringVar(value="1")
        self.shade_var = tk.BooleanVar(value=True)

        self.chain_lbl = ttk.Label(self.ctrl_frame, text="Chain Selection:")
        self.chain_lbl.grid(row=self._row, column=0, sticky="w", pady=3, padx=(0, 6))
        self.chain_combo = ttk.Combobox(
            self.ctrl_frame,
            textvariable=self.chain_sel_var,
            values=["Whole Complex", "Chain A", "Chain B"],
            state="readonly",
            width=16,
        )
        self.chain_combo.grid(row=self._row, column=1, sticky="ew", pady=3)
        self._row += 1

        self.add_field("Frame Stride:", ttk.Entry, textvariable=self.dssp_step_var, width=18)
        self.add_check("Shade / Mark Aβ42 Regions", self.shade_var)
        self.add_button("Run Direct DSSP (Trajectory)", lambda: self.run_in_thread(self.run_direct_dssp))

        self.add_separator()

        # ── Section 2: Multi-pH CSV Comparative Plots ────────────────────────
        self.csv_files = []
        self.csv_label_var = tk.StringVar(value="No CSVs selected")
        self.labels_var = tk.StringVar(value="pH 6.5, pH 7.4")
        self.peptide_var = tk.StringVar(value="Aβ42 Dimer")
        self.nres_var = tk.StringVar(value="42")
        self.focus_var = tk.StringVar(value="E H C")
        self.plot_type_var = tk.StringVar(value="Line Profiles")

        self.add_button("Select DSSP Matrix CSV(s)", self.select_csvs)
        lbl = ttk.Label(self.ctrl_frame, textvariable=self.csv_label_var, wraplength=180)
        lbl.grid(row=self._row, column=0, columnspan=2, sticky="w", pady=2)
        self._row += 1

        self.add_field("pH Labels (comma-sep):", ttk.Entry, textvariable=self.labels_var, width=18)
        self.add_field("Peptide Name:", ttk.Entry, textvariable=self.peptide_var, width=18)
        self.add_field("Residues / Chain:", ttk.Entry, textvariable=self.nres_var, width=18)
        self.add_field("Focus States (space):", ttk.Entry, textvariable=self.focus_var, width=18)
        self.add_field("Plot Type:", ttk.Combobox, textvariable=self.plot_type_var,
                       values=["Line Profiles", "Stacked Bars", "Dominant Heatmap"],
                       state="readonly", width=16)
        self.add_button("Generate Multi-pH DSSP Plot", lambda: self.run_in_thread(self.run_analysis))

    def sync_mode(self, mode):
        if mode == "dimer":
            self.chain_combo.configure(state="readonly")
        else:
            self.chain_sel_var.set("Chain A")
            self.chain_combo.configure(state="disabled")

    def run_direct_dssp(self):
        from MDAnalysis.analysis.dssp import DSSP

        u, cfg = self.app.load_fresh_universe()
        is_dimer = cfg["mode"] == "dimer"
        step = max(1, parse_optional_int(self.dssp_step_var.get(), 1))
        segA, segB = cfg["segA"], cfg["segB"]
        ph = cfg["ph"]
        ph_tag = ph.replace(".", "p")
        out_dir = cfg["out_dir"]

        if not is_dimer:
            sel_str = "protein"
            tag = "monomer"
        else:
            choice = self.chain_sel_var.get()
            if choice == "Chain A":
                sel_str = f"segid {segA} and protein"
                tag = "chainA"
            elif choice == "Chain B":
                sel_str = f"segid {segB} and protein"
                tag = "chainB"
            else:
                sel_str = f"(segid {segA} or segid {segB}) and protein"
                tag = "complex"

        protein = u.select_atoms(sel_str)
        if protein.n_atoms == 0:
            protein = u.select_atoms("protein")
        if protein.n_atoms == 0:
            raise ValueError(f"No protein atoms matched '{sel_str}'.")

        self.app.log(f"[DSSP] Running direct DSSP on '{sel_str}' ({protein.n_residues} residues, step={step})...")
        dssp = DSSP(protein).run(step=step)
        ss_data = np.asarray(dssp.results.dssp, dtype="<U2")
        ss_data = np.where(np.isin(ss_data, list(COIL_ALIASES)), "C", ss_data)
        resids = np.asarray(protein.residues.resids)
        frames = np.arange(0, len(u.trajectory), step)[:ss_data.shape[0]]

        # Export CSV compatible with multi-pH comparative plots
        csv_path = out_dir / f"dssp_pH{ph_tag}_{tag}.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Frame"] + [f"R{r}" for r in resids])
            for fr, row in zip(frames, ss_data):
                w.writerow([int(fr)] + row.tolist())
        self.app.log(f"[DSSP] Saved matrix CSV -> {csv_path}")

        png_path = out_dir / f"dssp_timeline_pH{ph_tag}_{tag}.png"
        self.app.root.after(0, lambda: self._plot_direct_timeline(
            ss_data, frames, resids, ph, tag, cfg["frames_per_ns"], png_path
        ))

    def _plot_direct_timeline(self, ss_data, frames, resids, ph, tag, fps, png_path):
        self.fig.clear()
        ax = self.fig.subplots(1, 1)
        s2i = {s: idx for idx, s in enumerate(DSSP_STATES)}
        num = np.vectorize(lambda c: s2i.get(c, s2i["C"]))(ss_data).T  # (n_res, n_frames)

        cmap = ListedColormap([DSSP_COLORS[s] for s in DSSP_STATES])
        bounds = np.arange(-0.5, len(DSSP_STATES), 1)
        time_ns = frames / fps

        im = ax.imshow(
            num, aspect="auto", origin="lower", cmap=cmap,
            norm=BoundaryNorm(bounds, cmap.N),
            extent=[time_ns[0], time_ns[-1] if len(time_ns) > 1 else 1.0, 0, len(resids)],
            interpolation="nearest",
        )
        tick_step = max(1, len(resids) // 12)
        ax.set_yticks(np.arange(0, len(resids), tick_step) + 0.5)
        ax.set_yticklabels(resids[::tick_step], fontsize=8)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Residue ID")
        ax.set_title(f"Direct DSSP Timeline – pH {ph} ({tag})", fontweight="bold")

        # Add vertical Aβ42 region strip on the right side of the timeline
        if self.shade_var.get():
            divider = make_axes_locatable(ax)
            rstrip = divider.append_axes("right", size="3.5%", pad=0.04)
            rstrip.set_ylim(0, len(resids))
            rstrip.set_xlim(0, 1)
            rstrip.set_xticks([])
            rstrip.set_yticks([])
            for sp in rstrip.spines.values():
                sp.set_visible(False)
            for idx, r in enumerate(resids):
                for r1, r2, col, _ in AB42_REGIONS_LIST:
                    if r1 <= r <= r2:
                        rstrip.axhspan(idx, idx + 1, color=col, alpha=0.9, linewidth=0)
                        break
            cax = divider.append_axes("right", size="4%", pad=0.18)
            cb = self.fig.colorbar(im, cax=cax, ticks=range(len(DSSP_STATES)))
        else:
            cb = self.fig.colorbar(im, ax=ax, ticks=range(len(DSSP_STATES)))

        cb.ax.set_yticklabels([DSSP_LABELS[s] for s in DSSP_STATES], fontsize=8)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[DSSP] Saved timeline plot -> {png_path}")

    def select_csvs(self):
        files = filedialog.askopenfilenames(title="Select DSSP matrix CSV file(s)",
                                            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if files:
            self.csv_files = list(files)
            self.csv_label_var.set(f"{len(files)} file(s): " + ", ".join(Path(f).name for f in files))
            if not self.labels_var.get().strip() or len(self.labels_var.get().split(",")) != len(files):
                self.labels_var.set(", ".join(Path(f).stem for f in files))

    def _load_dssp_csv(self, fp, n_res, is_dimer):
        rows = []
        with open(fp, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            ncols = len(header) - 1
            needed = 2 * n_res if is_dimer else n_res
            if ncols < needed:
                raise ValueError(f"{fp}: expected >= {needed} residue columns, found {ncols}.")
            for row in reader:
                if row:
                    rows.append([c.strip() for c in row[1:1 + needed]])
        mat = np.array(rows, dtype="<U2")
        mat = np.where(np.isin(mat, list(COIL_ALIASES)), "C", mat)
        if is_dimer:
            return list(range(1, n_res + 1)), mat[:, :n_res], mat[:, n_res:2 * n_res]
        return list(range(1, n_res + 1)), mat, None

    @staticmethod
    def _fracs(mat):
        nf = mat.shape[0]
        return {s: np.sum(mat == s, axis=0) / nf * 100.0 for s in DSSP_STATES}

    def run_analysis(self):
        if not self.csv_files:
            raise ValueError("Please select at least one DSSP CSV file first.")
        labels = [s.strip() for s in self.labels_var.get().split(",") if s.strip()]
        if len(labels) != len(self.csv_files):
            raise ValueError("Number of comma-separated pH labels must match selected CSV files.")

        n_res = int(self.nres_var.get())
        is_dimer = self.app.mode_var.get() == "dimer"
        focus = [s for s in self.focus_var.get().split() if s in DSSP_STATES] or ["E", "H", "C"]
        peptide = self.peptide_var.get().strip()
        plot_type = self.plot_type_var.get()
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        all_A, all_B = [], []
        res_ids = None
        for fp in self.csv_files:
            res_ids, dA, dB = self._load_dssp_csv(fp, n_res, is_dimer)
            all_A.append(self._fracs(dA))
            if is_dimer:
                all_B.append(self._fracs(dB))

        self.app.log(f"[DSSP] Loaded {len(self.csv_files)} CSV(s). Rendering {plot_type}...")
        self.app.root.after(0, lambda: self._render(res_ids, all_A, all_B if is_dimer else None,
                                                    labels, focus, peptide, plot_type, out_dir))

    def _render(self, res_ids, all_A, all_B, labels, focus, peptide, plot_type, out_dir):
        self.fig.clear()
        n_res = len(res_ids)
        gap = 3
        xA = np.arange(n_res)
        xB = np.arange(n_res) + n_res + gap if all_B is not None else None
        div_x = n_res + gap / 2.0 - 0.5
        show_reg = self.shade_var.get()

        x_segs = [xA] + ([xB] if xB is not None else [])
        r_segs = [res_ids] + ([res_ids] if xB is not None else [])

        if plot_type == "Line Profiles":
            axes = self.fig.subplots(len(focus), 1, sharex=True)
            if len(focus) == 1:
                axes = [axes]
            for ax_i, (ax, st) in enumerate(zip(axes, focus)):
                for i, lbl in enumerate(labels):
                    c = TAB10(i % 10)
                    ax.plot(xA, all_A[i][st], color=c, lw=1.6, marker="o", ms=2.5, label=f"{lbl} A")
                    if all_B is not None:
                        ax.plot(xB, all_B[i][st], color=c, lw=1.6, ls="--", marker="s", ms=2.5, label=f"{lbl} B")
                shade_ab42_regions(ax, xA, res_ids, show=show_reg, show_labels=(ax_i == len(focus) - 1))
                if all_B is not None:
                    shade_ab42_regions(ax, xB, res_ids, show=show_reg, show_labels=(ax_i == len(focus) - 1))
                    ax.axvline(div_x, color="#444", ls="--", lw=1.4)
                ax.set_ylabel(f"{DSSP_LABELS[st]} (%)")
                ax.set_ylim(0, 105)
                ax.grid(True, alpha=0.3)
            axes[0].legend(fontsize=8, ncol=2, loc="upper right")
            axes[-1].set_xlabel("Residue Index (Chain A | Chain B)" if all_B is not None else "Residue")
            self.fig.suptitle(f"DSSP Line Profiles — {peptide}", fontweight="bold")
            out_png = out_dir / "dssp_line_profiles.png"

        elif plot_type == "Stacked Bars":
            ax = self.fig.subplots(1, 1)
            active = [s for s in DSSP_STATES if any(np.any(d[s] > 1.0) for d in all_A + (all_B or []))]
            bar_w = 0.8 / len(labels)
            for i in range(len(labels)):
                for xb, fr in [(xA, all_A[i])] + ([(xB, all_B[i])] if all_B is not None else []):
                    xp = xb + (i - (len(labels) - 1) / 2) * bar_w
                    bot = np.zeros(n_res)
                    for st in active:
                        ax.bar(xp, fr[st], bar_w * 0.9, bottom=bot, color=DSSP_COLORS[st], lw=0)
                        bot += fr[st]
            shade_ab42_regions(ax, xA, res_ids, show=show_reg, alpha=0.08, show_labels=False)
            if all_B is not None:
                shade_ab42_regions(ax, xB, res_ids, show=show_reg, alpha=0.08, show_labels=False)
                ax.axvline(div_x, color="#444", ls="--", lw=1.6)
            patches = [mpatches.Patch(color=DSSP_COLORS[s], label=DSSP_LABELS[s]) for s in active]
            ax.legend(handles=patches, fontsize=8, ncol=4, loc="upper right")
            ax.set_ylim(0, 115)
            ax.set_ylabel("% Simulation Time")
            ax.set_xlabel("Residue Index (Chain A | Chain B)" if all_B is not None else "Residue")
            add_top_region_strip(ax, x_segs, r_segs, show=show_reg)
            ax.set_title(f"DSSP Stacked Bars — {peptide}", fontweight="bold", pad=18)
            out_png = out_dir / "dssp_stacked_bars.png"

        else:  # Dominant Heatmap
            ax = self.fig.subplots(1, 1)
            s2i = {s: idx for idx, s in enumerate(DSSP_STATES)}
            n_ph = len(labels)
            domA = np.array([[s2i[max(DSSP_STATES, key=lambda s: all_A[p][s][r])] for r in range(n_res)]
                             for p in range(n_ph)])
            if all_B is not None:
                domB = np.array([[s2i[max(DSSP_STATES, key=lambda s: all_B[p][s][r])] for r in range(n_res)]
                                 for p in range(n_ph)])
                mat = np.ma.masked_array(
                    np.concatenate([domA, np.zeros((n_ph, gap), int), domB], axis=1),
                    mask=np.concatenate([np.zeros_like(domA, bool), np.ones((n_ph, gap), bool),
                                         np.zeros_like(domB, bool)], axis=1),
                )
            else:
                mat = domA
            cmap = ListedColormap([DSSP_COLORS[s] for s in DSSP_STATES])
            cmap.set_bad("white")
            bounds = np.arange(-0.5, len(DSSP_STATES), 1)
            im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=BoundaryNorm(bounds, cmap.N))
            ax.set_yticks(np.arange(n_ph))
            ax.set_yticklabels(labels, fontweight="bold")
            ax.set_xlabel("Residue Index (Chain A | Chain B)" if all_B is not None else "Residue")
            add_top_region_strip(ax, x_segs, r_segs, show=show_reg)
            ax.set_title(f"Dominant Secondary Structure — {peptide}", fontweight="bold", pad=18)
            cb = self.fig.colorbar(im, ax=ax, ticks=range(len(DSSP_STATES)))
            cb.ax.set_yticklabels([DSSP_LABELS[s] for s in DSSP_STATES], fontsize=8)
            out_png = out_dir / "dssp_dominant_heatmap.png"

        self.fig.tight_layout()
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[DSSP] Saved plot -> {out_png}")


# =============================================================================
# TAB 7: PCA & FREE ENERGY LANDSCAPE (FEL)
# =============================================================================

class PCATab(BaseAnalysisTab):
    def build_controls(self):
        self.sel_var = tk.StringVar(value="protein and name CA")
        self.temp_var = tk.StringVar(value="310.15")
        self.bw_var = tk.StringVar(value="scott")
        self.grid_var = tk.StringVar(value="150")
        self.basins_var = tk.StringVar(value="3")
        self.sep_var = tk.StringVar(value="0.10")
        self.cutoff_var = tk.StringVar(value="0.001")
        self.unwrap_var = tk.BooleanVar(value=True)
        self.image_var = tk.BooleanVar(value=True)
        self.last_htmls = {}

        self.add_field("Selection:", ttk.Entry, textvariable=self.sel_var, width=18)
        self.add_field("Temperature (K):", ttk.Entry, textvariable=self.temp_var, width=18)
        self.add_field("KDE Bandwidth:", ttk.Entry, textvariable=self.bw_var, width=18)
        self.add_field("Grid Points:", ttk.Entry, textvariable=self.grid_var, width=18)
        self.add_field("Top Basins:", ttk.Entry, textvariable=self.basins_var, width=18)
        self.add_field("Basin Min Sep:", ttk.Entry, textvariable=self.sep_var, width=18)
        self.add_field("Density Cutoff:", ttk.Entry, textvariable=self.cutoff_var, width=18)
        self.add_check("Unwrap PBC", self.unwrap_var)
        self.image_cb = self.add_check("Image Chains Together (Dimer)", self.image_var)
        self.add_button("Run PCA + FEL Pipeline", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Open 3D FEL (HTML)", lambda: self._open_html("fel"))
        self.add_button("Open Convergence (HTML)", lambda: self._open_html("conv"))

        self.zero_mode_var = tk.StringVar(value="each_min")
        self.equal_frames_var = tk.BooleanVar(value=True)
        self.pooled_systems = []  # list of (label, psf, dcd)

        self.add_separator()
        self.add_field("Pooled Zero Mode:", ttk.Combobox, textvariable=self.zero_mode_var,
                       values=["each_min", "shared_min"], state="readonly", width=16)
        self.add_check("Equalize Frames (Pooled)", self.equal_frames_var)
        self.add_button("Add System to Pooled FEL", self.add_pooled_system)
        self.add_button("Clear Pooled Systems", self.clear_pooled_systems)
        self.add_button("Run Pooled Multi-pH FEL", lambda: self.run_in_thread(self.run_pooled_fel))

    def sync_mode(self, mode):
        if mode == "monomer":
            self.image_cb.configure(state="disabled")
        else:
            self.image_cb.configure(state="normal")

    def _open_html(self, key):
        path = self.last_htmls.get(key)
        if path and os.path.isfile(path):
            webbrowser.open(f"file://{os.path.abspath(path)}")
        else:
            messagebox.showinfo("Not Found", "Run the PCA + FEL analysis first.")

    def run_analysis(self):
        from scipy.stats import gaussian_kde
        from scipy.ndimage import label as nd_label, minimum_filter
        from sklearn.decomposition import PCA
        from MDAnalysis.analysis.dihedrals import Ramachandran
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        u, cfg = self.app.load_fresh_universe()
        mode = cfg["mode"]
        sel_str = self.sel_var.get().strip()
        temp_k = float(self.temp_var.get())
        bw_raw = self.bw_var.get().strip()
        bw = bw_raw if bw_raw in ("scott", "silverman") else float(bw_raw)
        grid_n = int(self.grid_var.get())
        n_basins = parse_optional_int(self.basins_var.get(), 3)
        min_sep = float(self.sep_var.get())
        dens_cut = float(self.cutoff_var.get())
        out_dir = cfg["out_dir"]
        prefix = str(out_dir / f"FEL_{mode}_pH{cfg['ph'].replace('.', 'p')}")

        if self.unwrap_var.get() and u.dimensions is not None and np.all(u.dimensions[:3] > 0):
            if hasattr(u, "bonds") and len(u.bonds) > 0:
                from MDAnalysis.transformations import unwrap as unwrap_tr
                u.trajectory.add_transformations(unwrap_tr(u.select_atoms("protein")))

        self.app.log(f"[PCA/FEL] Running in {mode.upper()} mode...")
        if mode == "dimer":
            ca = u.select_atoms(sel_str)
            if len(ca) == 0:
                raise ValueError(f"Selection '{sel_str}' returned 0 atoms.")
            coords, frames, boxes = [], [], []
            for ts in u.trajectory:
                coords.append(ca.positions.astype(np.float64))
                boxes.append(np.zeros(6) if ts.dimensions is None else np.array(ts.dimensions))
                frames.append(ts.frame)
            coords = np.array(coords)
            boxes = np.array(boxes)
            segs = ca.segids
            groups = [np.where(segs == sg)[0] for sg in dict.fromkeys(segs)]
            if self.image_var.get() and len(groups) > 1:
                for k in range(len(coords)):
                    L, ang = boxes[k][:3], boxes[k][3:]
                    if np.all(L > 0) and np.allclose(ang, 90.0, atol=1e-3):
                        ref = coords[k][groups[0]].mean(axis=0)
                        for g in groups[1:]:
                            d = coords[k][g].mean(axis=0) - ref
                            coords[k][g] -= L * np.round(d / L)
            fitted = fit_to_average(coords, np.arange(ca.n_atoms))
            feat = fitted.reshape(len(frames), -1).astype(np.float32)
        else:
            prot = u.select_atoms(sel_str).residues.atoms.select_atoms("protein")
            if len(prot) == 0:
                raise ValueError(f"No protein residues in '{sel_str}'.")
            ram = Ramachandran(prot).run()
            ang_rad = np.deg2rad(ram.results.angles)
            feat = np.concatenate([np.sin(ang_rad), np.cos(ang_rad)], axis=2).reshape(len(ang_rad), -1).astype(np.float32)
            frames = list(range(len(ang_rad)))

        n_comp = min(10, feat.shape[0], feat.shape[1])
        pca = PCA(n_components=n_comp)
        proj = pca.fit_transform(feat)
        pc12 = proj[:, :2]
        explained = pca.explained_variance_ratio_
        self.app.log(f"[PCA/FEL] PC1: {explained[0]*100:.1f}%, PC2: {explained[1]*100:.1f}% "
                     f"(Total: {(explained[0]+explained[1])*100:.1f}%)")

        # Thermodynamic FEL
        kT = 8.314e-3 * temp_k
        px, py = pc12[:, 0], pc12[:, 1]
        dx, dy = px.max() - px.min(), py.max() - py.min()
        bounds = (px.min() - 0.05 * dx, px.max() + 0.05 * dx, py.min() - 0.05 * dy, py.max() + 0.05 * dy)

        def calc_fel(subset=None):
            pts = pc12[subset] if subset is not None else pc12
            xi, yi = np.meshgrid(np.linspace(bounds[0], bounds[1], grid_n),
                                 np.linspace(bounds[2], bounds[3], grid_n))
            kde = gaussian_kde(np.vstack([pts[:, 0], pts[:, 1]]), bw_method=bw)
            P = kde(np.vstack([xi.ravel(), yi.ravel()])).reshape(xi.shape)
            with np.errstate(divide="ignore", invalid="ignore"):
                G = -kT * np.log(P)
            G[P < dens_cut * P.max()] = np.nan
            G -= np.nanmin(G)
            return xi, yi, G

        xi, yi, G = calc_fel()
        np.save(f"{prefix}_pca_coords.npy", pc12)
        np.save(f"{prefix}_fel_G.npy", G)
        np.save(f"{prefix}_explained_var.npy", explained)

        # Basin detection
        G_fill = np.where(np.isnan(G), np.nanmax(G) + 1, G)
        lmin = (G_fill == minimum_filter(G_fill, size=5)) & (~np.isnan(G))
        labelled, n_found = nd_label(lmin)
        minima = []
        for bid in range(1, n_found + 1):
            bG = np.where(labelled == bid, G_fill, np.inf)
            idx = np.unravel_index(np.argmin(bG), bG.shape)
            minima.append((G[idx], xi[idx], yi[idx]))
        minima.sort(key=lambda x: x[0])

        kept = []
        span_x, span_y = np.ptp(xi), np.ptp(yi)
        for cand in minima:
            if min_sep <= 0 or all(np.hypot((cand[1] - k[1]) / span_x, (cand[2] - k[2]) / span_y) >= min_sep for k in kept):
                kept.append(cand)
            if n_basins and len(kept) == n_basins:
                break

        rep_lines = ["Basin  DeltaG(kJ/mol)      PC1       PC2   Frame   VMD Command"]
        rep_pts = []
        frame_arr = np.array(frames)
        for rank, (dG, c1, c2) in enumerate(kept, 1):
            dists = np.hypot(pc12[:, 0] - c1, pc12[:, 1] - c2)
            bf = int(frame_arr[int(np.argmin(dists))])
            rep_pts.append((rank, c1, c2, dG, bf))
            cmd = f"animate goto {bf}; set sel [atomselect top all]; $sel writepdb basin{rank}.pdb"
            rep_lines.append(f"{rank:>5}  {dG:>14.3f}  {c1:>8.3f}  {c2:>8.3f}  {bf:>6}   {cmd}")

        rep_path = f"{prefix}_representative_frames.txt"
        with open(rep_path, "w") as f:
            f.write("\n".join(rep_lines) + "\n")
        self.app.log("[PCA/FEL] Representative frames:\n" + "\n".join(rep_lines))

        # Write 3D Plotly HTMLs
        fel_html = f"{prefix}_FEL.html"
        fig3d = go.Figure(data=[go.Surface(z=G, x=xi, y=yi, colorscale="jet_r")])
        fig3d.update_layout(title=f"3D Free Energy Landscape ({mode.upper()})", height=700,
                            scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="ΔG (kJ/mol)"))
        fig3d.write_html(fel_html)

        half = len(pc12) // 2
        xi1, yi1, G1 = calc_fel(np.arange(0, half))
        xi2, yi2, G2 = calc_fel(np.arange(half, len(pc12)))
        conv_html = f"{prefix}_convergence.html"
        figc = make_subplots(rows=1, cols=2, specs=[[{"type": "surface"}, {"type": "surface"}]],
                             subplot_titles=["First Half", "Second Half"])
        zmin, zmax = min(np.nanmin(G1), np.nanmin(G2)), max(np.nanmax(G1), np.nanmax(G2))
        figc.add_trace(go.Surface(z=G1, x=xi1, y=yi1, colorscale="jet_r", cmin=zmin, cmax=zmax, showscale=False), row=1, col=1)
        figc.add_trace(go.Surface(z=G2, x=xi2, y=yi2, colorscale="jet_r", cmin=zmin, cmax=zmax), row=1, col=2)
        figc.update_layout(title="FEL Convergence Check", height=600)
        figc.write_html(conv_html)

        self.last_htmls = {"fel": fel_html, "conv": conv_html}
        self.app.log(f"[PCA/FEL] Saved HTMLs -> {fel_html}, {conv_html}")
        self.app.root.after(0, lambda: self._plot_preview(xi, yi, G, explained, rep_pts, f"{prefix}_preview.png"))

    def _plot_preview(self, xi, yi, G, explained, rep_pts, png_path):
        self.fig.clear()
        ax1, ax2 = self.fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})

        cf = ax1.contourf(xi, yi, G, levels=25, cmap="jet_r")
        self.fig.colorbar(cf, ax=ax1, label="ΔG (kJ/mol)")
        for rank, c1, c2, dG, bf in rep_pts:
            ax1.scatter(c1, c2, c="red", marker="D", s=45, edgecolors="white", zorder=5)
            ax1.text(c1, c2, f" B{rank} (f{bf})", color="black", fontsize=8, fontweight="bold")
        ax1.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
        ax1.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
        ax1.set_title("2D FEL Preview (Open HTML for 3D)", fontweight="bold")

        xs = np.arange(1, len(explained) + 1)
        ax2.bar(xs, explained * 100, color="steelblue", label="Per-PC")
        ax2.plot(xs, np.cumsum(explained) * 100, "o-", color="crimson", label="Cumulative")
        ax2.set_xticks(xs)
        ax2.set_xlabel("PC")
        ax2.set_ylabel("Variance Explained (%)")
        ax2.set_title("PCA Scree Plot", fontweight="bold")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=300, bbox_inches="tight")
        self.refresh_canvas()

    def add_pooled_system(self):
        psf = filedialog.askopenfilename(title="Select Topology (PSF/PDB)",
                                         filetypes=[("Topology", "*.psf *.pdb"), ("All", "*.*")])
        if not psf:
            return
        dcd = filedialog.askopenfilename(title="Select Trajectory (DCD)",
                                         filetypes=[("DCD", "*.dcd"), ("All", "*.*")])
        if not dcd:
            return
        from tkinter import simpledialog
        lbl = simpledialog.askstring("System Label", "Enter pH / System Label (e.g., pH 7.4):",
                                     initialvalue=f"System {len(self.pooled_systems) + 1}")
        if lbl:
            self.pooled_systems.append((lbl.strip(), psf, dcd))
            self.app.log(f"[Pooled FEL] Added '{lbl}' ({Path(dcd).name}). Total: {len(self.pooled_systems)}")

    def clear_pooled_systems(self):
        self.pooled_systems.clear()
        self.app.log("[Pooled FEL] Cleared system list.")

    def run_pooled_fel(self):
        if len(self.pooled_systems) < 2:
            raise ValueError("Add at least 2 systems using 'Add System to Pooled FEL' first.")

        from sklearn.decomposition import PCA

        sel_str = self.sel_var.get().strip()
        temp_k = float(self.temp_var.get())
        grid_n = int(self.grid_var.get())
        dens_cut = float(self.cutoff_var.get())
        zero_mode = self.zero_mode_var.get()
        kT = 1.987204259e-3 * temp_k  # kcal/mol
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        systems = []
        for lbl, psf, dcd in self.pooled_systems:
            self.app.log(f"[Pooled FEL] Loading {lbl}: {dcd}")
            u = mda.Universe(psf, dcd)
            if self.unwrap_var.get():
                apply_pbc_unwrap_and_image(
                    u, is_dimer=(self.app.mode_var.get() == "dimer"),
                    segA=self.app.segA_var.get().strip() or "PROA",
                    segB=self.app.segB_var.get().strip() or "PROB",
                    do_unwrap=True, do_image_dimer=self.image_var.get(),
                    log_fn=self.app.log,
                )
            ca = u.select_atoms(sel_str)
            if len(ca) == 0:
                raise ValueError(f"Selection '{sel_str}' returned 0 atoms for {lbl}.")
            coords = np.array([ca.positions.astype(np.float64) for _ in u.trajectory])
            systems.append({"label": lbl, "coords": coords, "n_ca": len(ca)})

        if len({s["n_ca"] for s in systems}) != 1:
            raise ValueError("All systems must have the exact same number of selected atoms.")

        if self.equal_frames_var.get():
            n_use = min(len(s["coords"]) for s in systems)
            for s in systems:
                n = len(s["coords"])
                if n != n_use:
                    keep = np.unique(np.linspace(0, n - 1, n_use).round().astype(int))
                    s["coords"] = s["coords"][keep]

        pooled = np.concatenate([s["coords"] for s in systems], axis=0)
        fitted = fit_to_average(pooled, np.arange(systems[0]["n_ca"]))

        pca = PCA(n_components=2)
        pca.fit(fitted.reshape(len(fitted), -1))
        var = pca.explained_variance_ratio_

        start = 0
        for s in systems:
            n = len(s["coords"])
            f = fitted[start:start + n].reshape(n, -1)
            s["pc"] = pca.transform(f)
            start += n

        allpc = np.concatenate([s["pc"] for s in systems])
        dx, dy = np.ptp(allpc[:, 0]), np.ptp(allpc[:, 1])
        xi = np.linspace(allpc[:, 0].min() - 0.05 * dx, allpc[:, 0].max() + 0.05 * dx, grid_n)
        yi = np.linspace(allpc[:, 1].min() - 0.05 * dy, allpc[:, 1].max() + 0.05 * dy, grid_n)
        n_avg = int(np.mean([len(s["pc"]) for s in systems]))
        hx = allpc[:, 0].std() * n_avg ** (-1 / 6)
        hy = allpc[:, 1].std() * n_avg ** (-1 / 6)

        for s in systems:
            pts = s["pc"]
            Kx = np.exp(-0.5 * ((xi[:, None] - pts[None, :, 0]) / hx) ** 2) / (hx * np.sqrt(2 * np.pi))
            Ky = np.exp(-0.5 * ((yi[:, None] - pts[None, :, 1]) / hy) ** 2) / (hy * np.sqrt(2 * np.pi))
            s["P"] = (Ky @ Kx.T) / len(pts)

        Pmax_all = max(s["P"].max() for s in systems)
        for s in systems:
            Pref = Pmax_all if zero_mode == "shared_min" else s["P"].max()
            Pthr = dens_cut * Pref
            with np.errstate(divide="ignore", invalid="ignore"):
                G = -kT * np.log(s["P"] / Pref)
            G[s["P"] < Pthr] = np.nan
            s["G"] = G

        out_png = out_dir / "FEL_pooled_2D.png"
        self.app.root.after(0, lambda: self._plot_pooled_2d(systems, xi, yi, var, out_png))

    def _plot_pooled_2d(self, systems, xi, yi, var, out_png):
        from matplotlib import colors as mpl_colors
        self.fig.clear()
        gmin = min(np.nanmin(s["G"]) for s in systems)
        gmax = max(np.nanmax(s["G"]) for s in systems)
        levels = np.arange(np.floor(gmin / 0.5) * 0.5, np.ceil(gmax / 0.5) * 0.5 + 0.5, 0.5)
        norm = mpl_colors.Normalize(vmin=gmin, vmax=gmax)

        n = len(systems)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        axes = self.fig.subplots(nrows, ncols, squeeze=False)
        cs = None
        for i, s in enumerate(systems):
            ax = axes.flat[i]
            Gm = np.ma.masked_invalid(s["G"])
            cs = ax.contourf(xi, yi, Gm, levels=levels, cmap="jet_r", norm=norm)
            ax.contour(xi, yi, Gm, levels=levels[::2], colors="k", linewidths=0.25, alpha=0.5)
            ax.set_title(f"({chr(97 + i)}) {s['label']}", fontsize=10, fontweight="bold")
            ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)")
            ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
        for ax in axes.flat[n:]:
            ax.set_visible(False)

        cb = self.fig.colorbar(cs, ax=axes.flat[:n].tolist(), shrink=0.8)
        cb.set_label("ΔG (kcal/mol)")
        self.fig.tight_layout()
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[Pooled FEL] Saved 2D plot -> {out_png}")


# =============================================================================
# TAB 8: CONTACT ANALYSIS (DIMER ONLY)
# =============================================================================

class ContactTab(BaseAnalysisTab):
    def build_controls(self):
        self.cutoff_var = tk.StringVar(value="4.5")
        self.rstart_var = tk.StringVar(value="1")
        self.rend_var = tk.StringVar(value="42")
        self.start_var = tk.StringVar(value="")
        self.stop_var = tk.StringVar(value="")
        self.skip_var = tk.StringVar(value="1")
        self.cmap_var = tk.StringVar(value="hot_r")
        self.vmax_var = tk.StringVar(value="")
        self.custom_reg_var = tk.StringVar(value="")
        self.regions_var = tk.BooleanVar(value=True)

        self.add_field("Heavy-Atom Cutoff (Å):", ttk.Entry, textvariable=self.cutoff_var, width=16)
        self.add_field("Residue Start:", ttk.Entry, textvariable=self.rstart_var, width=16)
        self.add_field("Residue End:", ttk.Entry, textvariable=self.rend_var, width=16)
        self.add_field("Start Frame (opt):", ttk.Entry, textvariable=self.start_var, width=16)
        self.add_field("Stop Frame (opt):", ttk.Entry, textvariable=self.stop_var, width=16)
        self.add_field("Frame Skip:", ttk.Entry, textvariable=self.skip_var, width=16)
        self.add_field("Colormap:", ttk.Combobox, textvariable=self.cmap_var,
                       values=["hot_r", "viridis", "inferno", "Blues", "Reds", "magma_r"], width=14)
        self.add_field("Color Max vmax (opt):", ttk.Entry, textvariable=self.vmax_var, width=16)
        self.add_field("Custom Region (L:s-e):", ttk.Entry, textvariable=self.custom_reg_var, width=16)
        self.add_check("Show Aβ42 Region Strips", self.regions_var)
        self.add_button("Run Contact Analysis", lambda: self.run_in_thread(self.run_analysis))
        self.add_separator()
        self.add_button("Compare Multi-pH Contact Maps (.npy/.csv)", self.compare_contact_maps)

    def run_analysis(self):
        u, cfg = self.app.load_fresh_universe()
        if cfg["mode"] != "dimer":
            raise ValueError("Inter-chain Contact Analysis is only available in Dimer mode.")

        cutoff = float(self.cutoff_var.get())
        rstart, rend = int(self.rstart_var.get()), int(self.rend_var.get())
        start = parse_optional_int(self.start_var.get(), None)
        stop = parse_optional_int(self.stop_var.get(), None)
        skip = int(self.skip_var.get())
        segA = cfg["segA"]
        segB = cfg["segB"]

        res_ids = list(range(rstart, rend + 1))
        selA = [u.select_atoms(f"segid {segA} and resid {r} and not name H*") for r in res_ids]
        selB = [u.select_atoms(f"segid {segB} and resid {r} and not name H*") for r in res_ids]
        if any(len(s) == 0 for s in selA) or any(len(s) == 0 for s in selB):
            raise ValueError("Some residues in range have 0 heavy atoms. Check segid / residue range.")

        agA = u.atoms[np.concatenate([s.indices for s in selA])]
        agB = u.atoms[np.concatenate([s.indices for s in selB])]
        offA = np.r_[0, np.cumsum([len(s) for s in selA])[:-1]]
        offB = np.r_[0, np.cumsum([len(s) for s in selB])[:-1]]

        contacts = np.zeros((len(selA), len(selB)), dtype=np.float64)
        n_used = 0
        self.app.log(f"[Contacts] Computing inter-chain contacts (cutoff={cutoff} Å, skip={skip})...")

        for ts in u.trajectory[start:stop:skip]:
            box = ts.dimensions if (ts.dimensions is not None and np.all(ts.dimensions[:3] > 0)) else None
            D = distance_array(agA.positions, agB.positions, box=box)
            dmin = np.minimum.reduceat(np.minimum.reduceat(D, offA, axis=0), offB, axis=1)
            contacts += (dmin <= cutoff)
            n_used += 1

        if n_used == 0:
            raise ValueError("0 frames analyzed. Check start/stop/skip.")
        freq = contacts / n_used

        ph = cfg["ph"]
        out_dir = cfg["out_dir"]
        prefix = out_dir / f"contacts_{cfg['mode']}_pH{ph.replace('.', 'p')}"
        np.save(f"{prefix}_contacts.npy", freq)
        with open(f"{prefix}_meta.json", "w") as fh:
            json.dump({"pH": ph, "cutoff_A": cutoff, "n_frames": n_used,
                       "resid_start": rstart, "resid_end": rend, "segA": segA, "segB": segB}, fh, indent=2)
        self.app.log(f"[Contacts] Saved matrix -> {prefix}_contacts.npy (max={freq.max():.3f})")

        regions = dict(AB42_CONTACT_REGIONS) if self.regions_var.get() else {}
        custom_txt = self.custom_reg_var.get().strip()
        if custom_txt:
            for item in custom_txt.split(","):
                if ":" in item and "-" in item:
                    lbl, rng = item.split(":", 1)
                    s, e = [int(x) for x in rng.split("-")]
                    regions[lbl.strip()] = (s, e, "#9B59B6")

        vmax = parse_optional_float(self.vmax_var.get(), None)
        cmap = self.cmap_var.get()
        self.app.root.after(0, lambda: self._plot_heatmap(freq, res_ids, regions, ph, n_used,
                                                          True, cmap, vmax, f"{prefix}_heatmap.png"))

    def _plot_heatmap(self, freq, res_ids, regions, ph, n_frames, is_dimer, cmap, vmax, png_path):
        self.fig.clear()
        ax = self.fig.subplots(1, 1)
        vmax_use = vmax if vmax is not None else max(float(freq.max()), 1e-6)
        im = ax.imshow(freq, origin="lower", aspect="equal", cmap=cmap, vmin=0, vmax=vmax_use, interpolation="nearest")

        ticks = [i for i, r in enumerate(res_ids) if r % 5 == 0 or r == res_ids[0]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(res_ids[i]) for i in ticks], fontsize=8)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(res_ids[i]) for i in ticks], fontsize=8)
        ax.set_xlabel("Monomer B — Residue" if is_dimer else "Residue")
        ax.set_ylabel("Monomer A — Residue" if is_dimer else "Residue")

        divider = make_axes_locatable(ax)
        if regions:
            first, last, n = res_ids[0], res_ids[-1], len(res_ids)
            top = divider.append_axes("top", size="4%", pad=0.04)
            right = divider.append_axes("right", size="4%", pad=0.04)
            top.set_xlim(-0.5, n - 0.5); top.set_ylim(0, 1)
            right.set_ylim(-0.5, n - 0.5); right.set_xlim(0, 1)
            for strip in (top, right):
                strip.set_xticks([]); strip.set_yticks([])
                for sp in strip.spines.values():
                    sp.set_visible(False)
            for lbl, (s_r, e_r, col) in regions.items():
                lo, hi = max(s_r, first), min(e_r, last)
                if lo <= hi:
                    s, e = (lo - first) - 0.5, (hi - first) + 0.5
                    top.axvspan(s, e, color=col, alpha=0.9)
                    right.axhspan(s, e, color=col, alpha=0.9)

        cax = divider.append_axes("right", size="4%", pad=0.35)
        self.fig.colorbar(im, cax=cax, label="Contact Frequency (0–1)")
        kind = "Inter-chain" if is_dimer else "Intra-chain"
        ax.set_title(f"Aβ42 {kind} Contacts | pH {ph} ({n_frames} frames)", fontsize=11, pad=18)

        self.fig.tight_layout()
        self.fig.savefig(png_path, dpi=250, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[Contacts] Saved heatmap -> {png_path}")

    def compare_contact_maps(self):
        files = filedialog.askopenfilenames(
            title="Select per-pH Contact Matrix files (.npy or .csv)",
            filetypes=[("Matrix files", "*.npy *.csv"), ("All files", "*.*")],
        )
        if not files:
            return
        out_dir = Path(self.app.out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        mats, labels = [], []
        for fp in files:
            p = Path(fp)
            mat = np.load(p) if p.suffix == ".npy" else np.loadtxt(p, delimiter=",")
            mats.append(mat)
            labels.append(p.stem)

        n = len(mats)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        self.fig.clear()
        axes = self.fig.subplots(nrows, ncols, squeeze=False)
        self.fig.suptitle("Contact Frequency Map – pH Comparison", fontsize=13, fontweight="bold")

        im = None
        for i, (mat, lbl) in enumerate(zip(mats, labels)):
            ax = axes.flat[i]
            im = ax.imshow(mat, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0, aspect="equal")
            ax.set_title(lbl, fontsize=10, fontweight="bold")
            ax.set_xlabel("Residue")
            ax.set_ylabel("Residue")
        for ax in axes.flat[n:]:
            ax.set_visible(False)

        if im is not None:
            cb = self.fig.colorbar(im, ax=axes.flat[:n].tolist(), shrink=0.8)
            cb.set_label("Contact Frequency")

        self.fig.tight_layout()
        out_png = out_dir / "contacts_pH_comparison.png"
        self.fig.savefig(out_png, dpi=300, bbox_inches="tight")
        self.refresh_canvas()
        self.app.log(f"[Contacts] Saved multi-pH comparison -> {out_png}")


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================

class AB42AnalyzerApp:
    def __init__(self, root):
        self.root = root
        apply_modern_theme(self.root)
        self.root.title("Aβ42 MD Trajectory Analyzer (Monomer & Dimer) — V6")
        self.root.geometry("1280x860")

        self.psf_var = tk.StringVar()
        self.dcd_files = []
        self.dcd_display_var = tk.StringVar()
        self.out_dir_var = tk.StringVar(value=str(Path.cwd() / "md_analysis_out"))
        self.mode_var = tk.StringVar(value="dimer")
        self.ph_var = tk.StringVar(value="7.4")
        self.segA_var = tk.StringVar(value="PROA")
        self.segB_var = tk.StringVar(value="PROB")
        self.fps_var = tk.StringVar(value="10.0")
        self.status_var = tk.StringVar(value="Ready — Load PSF and DCD files to begin.")

        self.tab_instances = []
        self.contact_tab_idx = None

        self._build_top_bar()
        self._build_tabs()
        self._build_log_panel()

        # Bind global Monomer / Dimer mode changes to all tabs and top-bar widgets
        self.mode_var.trace_add("write", lambda *_: self._sync_all_mode_widgets())
        self._sync_all_mode_widgets()

    def _build_top_bar(self):
        top = ttk.LabelFrame(self.root, text="Trajectory & Global Settings", padding=8)
        top.pack(fill=tk.X, padx=8, pady=(6, 2))

        # Row 0: PSF & DCD
        ttk.Label(top, text="PSF File:").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Entry(top, textvariable=self.psf_var, width=38).grid(row=0, column=1, columnspan=2, sticky="ew", padx=4)
        ttk.Button(top, text="Browse PSF", command=self.browse_psf).grid(row=0, column=3, padx=4)

        ttk.Label(top, text="DCD File(s):").grid(row=0, column=4, sticky="w", padx=(12, 4))
        ttk.Entry(top, textvariable=self.dcd_display_var, width=38).grid(row=0, column=5, columnspan=2, sticky="ew", padx=4)
        ttk.Button(top, text="Browse DCD(s)", command=self.browse_dcd).grid(row=0, column=7, padx=4)

        # Row 1: Output Dir & Global Params
        ttk.Label(top, text="Output Dir:").grid(row=1, column=0, sticky="w", padx=4, pady=(6, 0))
        ttk.Entry(top, textvariable=self.out_dir_var, width=38).grid(row=1, column=1, columnspan=2, sticky="ew", padx=4, pady=(6, 0))
        ttk.Button(top, text="Browse Dir", command=self.browse_out).grid(row=1, column=3, padx=4, pady=(6, 0))

        sub = ttk.Frame(top)
        sub.grid(row=1, column=4, columnspan=4, sticky="ew", padx=(12, 4), pady=(6, 0))
        ttk.Label(sub, text="Mode:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Combobox(sub, textvariable=self.mode_var, values=["dimer", "monomer"],
                     state="readonly", width=9).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(sub, text="pH:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Entry(sub, textvariable=self.ph_var, width=6).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(sub, text="segA:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Entry(sub, textvariable=self.segA_var, width=6).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(sub, text="segB:").pack(side=tk.LEFT, padx=(0, 3))
        self.segB_entry = ttk.Entry(sub, textvariable=self.segB_var, width=6)
        self.segB_entry.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(sub, text="Frames/ns:").pack(side=tk.LEFT, padx=(0, 3))
        ttk.Entry(sub, textvariable=self.fps_var, width=6).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(sub, text="Validate Trajectory", command=self.validate_trajectory).pack(side=tk.RIGHT)

        top.columnconfigure(1, weight=1)
        top.columnconfigure(5, weight=1)

    def _build_tabs(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        tabs = [
            ("RMSD", RMSDTab),
            ("RMSF", RMSFTab),
            ("RG", RGTab),
            ("H-Bond", HBondTab),
            ("SASA", SASATab),
            ("DSSP", DSSPTab),
            ("PCA / FEL", PCATab),
            ("Contact Analysis", ContactTab),
        ]
        for idx, (title, cls) in enumerate(tabs):
            inst = cls(self.notebook, self)
            self.tab_instances.append(inst)
            self.notebook.add(inst, text=title)
            if cls is ContactTab:
                self.contact_tab_idx = idx

    def _sync_all_mode_widgets(self):
        mode = self.mode_var.get()
        is_monomer = (mode == "monomer")

        # Disable segB entry in monomer mode
        self.segB_entry.configure(state="disabled" if is_monomer else "normal")

        # Disable Contact Analysis tab in monomer mode
        if self.contact_tab_idx is not None:
            if is_monomer:
                if self.notebook.index("current") == self.contact_tab_idx:
                    self.notebook.select(0)
                self.notebook.tab(self.contact_tab_idx, state="disabled")
            else:
                self.notebook.tab(self.contact_tab_idx, state="normal")

        # Sync all tab-level chain/dimer widgets
        for tab in self.tab_instances:
            tab.sync_mode(mode)

    def _build_log_panel(self):
        bottom = ttk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=8, pady=(0, 6))

        status_bar = ttk.Frame(bottom)
        status_bar.pack(fill=tk.X)
        ttk.Label(status_bar, textvariable=self.status_var).pack(side=tk.LEFT)
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)

        self.log_box = scrolledtext.ScrolledText(bottom, height=6, font=("Consolas", 9), state=tk.DISABLED)
        self.log_box.pack(fill=tk.X, pady=(4, 0))

    def browse_psf(self):
        fp = filedialog.askopenfilename(title="Select PSF Topology",
                                        filetypes=[("PSF files", "*.psf"), ("All files", "*.*")])
        if fp:
            self.psf_var.set(fp)

    def browse_dcd(self):
        fps = filedialog.askopenfilenames(title="Select DCD Trajectory File(s)",
                                          filetypes=[("DCD files", "*.dcd"), ("All files", "*.*")])
        if fps:
            self.dcd_files = list(fps)
            self.dcd_display_var.set("; ".join(fps))

    def browse_out(self):
        d = filedialog.askdirectory(title="Select Output Directory")
        if d:
            self.out_dir_var.set(d)

    def load_fresh_universe(self):
        psf = self.psf_var.get().strip()
        dcds = self.dcd_files if self.dcd_files else [
            s.strip() for s in self.dcd_display_var.get().split(";") if s.strip()
        ]
        if not psf or not dcds:
            raise ValueError("Please load both a PSF file and at least one DCD file first.")
        out_dir = Path(self.out_dir_var.get().strip() or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        u = mda.Universe(psf, dcds[0] if len(dcds) == 1 else dcds)
        cfg = {
            "mode": self.mode_var.get(),
            "ph": self.ph_var.get().strip() or "7.0",
            "segA": self.segA_var.get().strip() or "PROA",
            "segB": self.segB_var.get().strip() or "PROB",
            "frames_per_ns": float(self.fps_var.get() or 10.0),
            "out_dir": out_dir,
        }
        return u, cfg

    def validate_trajectory(self):
        def _job():
            self.set_busy(True)
            try:
                u, cfg = self.load_fresh_universe()
                segs = sorted(set(u.atoms.segids))
                prot = u.select_atoms("protein")
                msg = (f"[VALIDATED] Atoms: {len(u.atoms)} (protein: {len(prot)}) | "
                       f"Frames: {len(u.trajectory)} ({len(u.trajectory)/cfg['frames_per_ns']:.2f} ns) | "
                       f"SegIDs: {', '.join(segs)}")
                self.log(msg)
                self.root.after(0, lambda: self.status_var.set(msg))
            except Exception as exc:
                self.log(f"[ERROR] {exc}")
                self.root.after(0, lambda e=exc: messagebox.showerror("Load Error", str(e)))
            finally:
                self.set_busy(False)

        threading.Thread(target=_job, daemon=True).start()

    def log(self, text):
        def _append():
            self.log_box.configure(state=tk.NORMAL)
            self.log_box.insert(tk.END, text + "\n")
            self.log_box.see(tk.END)
            self.log_box.configure(state=tk.DISABLED)
        self.root.after(0, _append)

    def set_busy(self, busy):
        def _toggle():
            if busy:
                self.progress.start(12)
                self.status_var.set("Running analysis...")
            else:
                self.progress.stop()
                self.status_var.set("Ready.")
        self.root.after(0, _toggle)


if __name__ == "__main__":
    root = tk.Tk()
    app = AB42AnalyzerApp(root)
    root.mainloop()
