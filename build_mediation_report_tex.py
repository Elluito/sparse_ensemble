"""
LaTeX report of the dense-saturation mediation analysis (kernel size -> dense saturation -> scaled accuracy loss Δ) for
ResNet-50, ResNet-18, VGG-19 and DiracNet-50, all pruning rates, focused on pruning rate 0.9 (0.99 for DiracNet-50).

Every number comes from the analysis outputs:
  summary_mediation/mediation_summary_four_networks_dense_saturation_results.json   (PR 0.7-0.9, DiracNet-50 0.9-0.99;
                                                                                    run sets all / filtered / lr_filter / chance_filter)
  dense_saturation_mediation/mediation_diracnet50_high_pr_dense_saturation_results.json  (DiracNet-50 0.7, 0.8; identity link)
  dense_saturation_mediation/mediation_lr_sweep_all_models_dense_saturation_results.json (per-lr means for the chance-ceiling plot)
  deck_src/identity_data.json                                                        (identity-pruning measurements)

Diagrams are TikZ, the across-pruning-rate charts pgfplots; the per-network scatter / effect figures are the PDFs made by
the analysis scripts (the filtered ones are copied into dense_saturation_mediation/images).

Output: statistical_analysis_saturation_prunability/dense_saturation_mediation/mediation_analysis_four_networks_dense_saturation.tex
Usage:  python build_mediation_report_tex.py && (cd statistical_analysis_saturation_prunability/dense_saturation_mediation && latexmk -pdf mediation_analysis_four_networks_dense_saturation.tex)
"""
import json
import re
import shutil

ROOT = "statistical_analysis_saturation_prunability"
OUT_DIR = f"{ROOT}/dense_saturation_mediation"
OUT = f"{OUT_DIR}/mediation_analysis_four_networks_dense_saturation.tex"

S = json.load(open(f"{ROOT}/summary_mediation/mediation_summary_four_networks_dense_saturation_results.json"))["results"]
H = json.load(open(f"{OUT_DIR}/mediation_diracnet50_high_pr_dense_saturation_results.json"))
L = json.load(open(f"{OUT_DIR}/mediation_lr_sweep_all_models_dense_saturation_results.json"))
ID = json.load(open(f"{ROOT}/deck_src/identity_data.json"))

NETS = ["resnet50", "resnet18", "vgg19", "diracnet50"]
LAB = {"resnet50": "ResNet-50", "resnet18": "ResNet-18", "vgg19": "VGG-19", "diracnet50": "DiracNet-50"}
COLOR = {"resnet50": "cR50", "resnet18": "cR18", "vgg19": "cVGG", "diracnet50": "cDIR"}
HEAD = {"resnet50": "0.9", "resnet18": "0.9", "vgg19": "0.9", "diracnet50": "0.99"}
PRS = {"resnet50": ["0.7", "0.8", "0.9"], "resnet18": ["0.7", "0.8", "0.9"], "vgg19": ["0.7", "0.8", "0.9"],
       "diracnet50": ["0.7", "0.8", "0.9", "0.95", "0.97", "0.99"]}
OM = ["additive", "interaction", "interaction + x^2"]
OMLAB = {"additive": "additive", "interaction": "interaction", "interaction + x^2": "interaction $+\\,x^2$"}
VLAB = {"all": "all runs", "lr_filter": "lr filter only", "chance_filter": "chance filter only", "filtered": "both filters"}


def R(m, pr, v="all"):
    """Result dict. DiracNet-50 at 0.7 / 0.8 comes from the high-PR file; it has no collapsed runs there, so its
    'trained' variant (lr >= 0.003) is exactly the 'filtered' run set."""
    if m == "diracnet50" and pr in ("0.7", "0.8"):
        return H["mediation"][pr]["trained" if v == "filtered" else v]
    return S[m][pr][v]


def nch(r):
    return sum(r["chance_by_rf"].values())


def f(x, d=2, sign=True):
    return f"${x:+.{d}f}$" if sign else f"${x:.{d}f}$"


def g(m, pr, v, om, e, k="est", d=2):
    return f(R(m, pr, v)["effects"][om][e][k], d)


def ci(x, d=2):
    return f"${x['est']:+.{d}f}$ {{\\scriptsize$[{x['lo']:+.{d}f},\\,{x['hi']:+.{d}f}]$}}"


def ratios(r):
    return " / ".join(f"{r['effects'][m]['NIE / TE']['est']:.2f}" for m in OM)


def dom(r):
    return f"{r['dominance']['scaled_saturation']['pct']:.0f}\\%"


def pfmt(p):
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$" if p < 0.01 else f"${p:.2f}$"


def stars(p):
    return "^{***}" if p < 0.001 else "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


def net(m):
    return f"\\textcolor{{{COLOR[m]}}}{{\\textbf{{{LAB[m]}}}}}"


# ------------------------------------------------------------------------------------------------ tables
def table_overview(v):
    rows = []
    for m in NETS:
        r = R(m, HEAD[m], v)
        e = r["effects"]["additive"]
        rows.append(f"{net(m)} & {HEAD[m]} & {r['n']} & {nch(r)} & {r['R2']['mediator']:.2f} & {ci(e['TE'])} & {ci(e['NDE'])} & "
                    f"{ci(e['NIE'])} & {ratios(r)} & {dom(r)} \\\\")
    return "\n".join(rows)


def table_effects(pr_of, v):
    rows = []
    for m in NETS:
        pr = pr_of[m]
        r = R(m, pr, v)
        for i, om in enumerate(OM):
            e = r["effects"][om]
            first = f"\\multirow{{3}}{{*}}{{{net(m)}}}" if i == 0 else ""
            rows.append(f"{first} & {OMLAB[om]} & {r['R2'][om]:.3f} & {ci(e['NDE'])} & {ci(e['NIE'])} & {ci(e['TE'])} & {ci(e['NIE / TE'])} \\\\")
        rows.append("\\addlinespace")
    return "\n".join(rows[:-1])


def table_dominance(pr_of, v):
    rows = []
    for m in NETS:
        r = R(m, pr_of[m], v)
        dx, dy = r["dominance"]["scaled_saturation"], r["dominance"]["Kernel_Size"]
        shared = dx["alone"] + dy["alone"] - r["R2_both"]
        gx, gy = (dx["alone"] + dx["unique"]) / 2, (dy["alone"] + dy["unique"]) / 2
        rows.append(f"{net(m)} & {pr_of[m]} & {dx['alone']:.3f} & {dy['alone']:.3f} & {r['R2_both']:.3f} & {dx['unique']:.3f} ({pfmt(dx['p_last'])}) & "
                    f"{dy['unique']:.3f} ({pfmt(dy['p_last'])}) & {shared:+.3f} & {gx:.3f} & {gy:.3f} & \\textbf{{{dx['pct']:.0f}\\%}} \\\\")
    return "\n".join(rows)


def table_within(pr_of, v):
    rows = []
    for m in NETS:
        r = R(m, pr_of[m], v)
        w = r["within"]
        cells = " & ".join(f"${w[k]['slope']:+.2f}{stars(w[k]['p'])}$ {{\\scriptsize($R^2$ {w[k]['R2']:.2f})}}" for k in sorted(w))
        it = r["interaction"]["scaled_saturation:Kernel_Size"]
        rows.append(f"{net(m)} & {pr_of[m]} & {cells} & ${it['coef']:+.3f}{stars(it['p'])}$ \\\\")
    return "\n".join(rows)


def table_runsets():
    rows = []
    for v in ["all", "lr_filter", "chance_filter", "filtered"]:
        cells = []
        for m in NETS:
            r = R(m, HEAD[m], v)
            cells.append(f"{r['n']} & {ratios(r)} & {dom(r)}")
        rows.append(f"{VLAB[v]} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def table_counts():
    rows = []
    for m in NETS:
        r = R(m, HEAD[m], "all")
        rf = r["chance_by_rf"]
        fr = R(m, HEAD[m], "filtered")
        rows.append(f"{net(m)} & {HEAD[m]} & {' / '.join(str(r['n_by_rf'][k]) for k in sorted(r['n_by_rf']))} & "
                    f"{' / '.join(str(rf[k]) for k in sorted(rf))} & {r['n_lr_below_min']} & "
                    f"{' / '.join(str(fr['n_by_rf'][k]) for k in sorted(fr['n_by_rf']))} \\\\")
    return "\n".join(rows)


def table_pr(m):
    rows = []
    for pr in PRS[m]:
        for v in ["all", "filtered"]:
            r = R(m, pr, v)
            e = r["effects"]["additive"]
            small = abs(e["TE"]["est"]) < 0.05
            rat = ratios(r)
            rat = f"\\textcolor{{gray}}{{{rat}}}" if small else rat
            hl = "\\rowcolor{headrow}" if pr == HEAD[m] else ""
            rows.append(f"{hl}{pr if v == 'all' else ''} & {VLAB[v]} & {r['n']} & {nch(r)} & {ci(e['TE'])} & {ci(e['NDE'])} & {ci(e['NIE'])} & {rat} & {dom(r)} \\\\")
    return "\n".join(rows)


def table_identity():
    rows = []
    for pr in ["0.7", "0.8", "0.9", "0.95", "0.97", "0.99"]:
        k = H["identity_link"][pr]
        rows.append(f"{pr} & {k['kept_frac_identity_taps_min']:.3f} & {k['learned_kept_mean']:.3f} & {k['learned_energy_kept_mean']:.3f} & "
                    f"{k['R2_ks']:.3f} & {k['R2_ks_sat']:.3f} & {k['R2_ks_le']:.3f} & {k['R2_ks_sat_le']:.3f} \\\\")
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------ pgfplots data
def coords(pairs):
    return " ".join(f"({x},{y:.4f})" for x, y in pairs)


def pr_plot(quantity, ylabel, ymin=None, ymax=None, v="all"):
    """One pgfplots axis: quantity across pruning rates, one line per network."""
    plots = []
    for m in NETS:
        pts = []
        for pr in PRS[m]:
            r = R(m, pr, v)
            pts.append((pr, quantity(r)))
        plots.append(f"\\addplot[{COLOR[m]}, thick, mark=*, mark size=1.6pt] coordinates {{{coords(pts)}}};")
    lim = (f"ymin={ymin}," if ymin is not None else "") + (f"ymax={ymax}," if ymax is not None else "")
    return (f"\\begin{{axis}}[prplot, ylabel={{{ylabel}}}, {lim}]\n" + "\n".join(plots) + "\n\\end{axis}")


def ceiling_plot(pr, m="vgg19"):
    b = L[m][pr]["all"]["by_lr"]
    out = []
    marks = {"1": "*", "2": "square*", "3": "triangle*", "4": "diamond*"}
    shades = {"1": "cVGG!100", "2": "cVGG!75", "3": "cVGG!50", "4": "cVGG!30"}
    for k in ["1", "2", "3", "4"]:
        out.append(f"\\addplot[only marks, mark={marks[k]}, mark size=1.7pt, color={shades[k]}] coordinates {{{coords(zip(b[k]['sat'], b[k]['sd']))}}};"
                   f"\\addlegendentry{{RF {k}}}")
    return "\n".join(out)


def identity_plot():
    prs = ["0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "0.97", "0.99"]
    s = ID["summary"]
    lines = []
    for key, col, lab in [("kept_frac_identity_taps", "cDIR", "identity centre taps"), ("kept_frac_learned_only", "cR18", "learned weights"),
                          ("cf_kept_frac_identity_taps", "gray", "identity taps, learned value only")]:
        lines.append(f"\\addplot[{col}, thick, mark=*, mark size=1.4pt] coordinates {{{coords((p, s[key][p]) for p in prs)}}};\\addlegendentry{{{lab}}}")
    return "\n".join(lines)


def stage_plot():
    prs = ["0.5", "0.6", "0.7", "0.8", "0.9", "0.95", "0.97", "0.99"]
    cols = ["cDIR!100!black", "cDIR", "cDIR!60", "cDIR!30"]
    return "\n".join(f"\\addplot[{cols[st]}, thick, mark=*, mark size=1.4pt] coordinates {{{coords((p, ID['stage_energy'][p][str(st)]) for p in prs)}}};"
                     f"\\addlegendentry{{stage {st + 1}}}" for st in range(4))


def runset_bars(key):
    out = []
    for v, col in [("all", "cGrey"), ("lr_filter", "cR18"), ("chance_filter", "cDIR"), ("filtered", "cNavy")]:
        out.append(f"\\addplot[fill={col}, draw=none] coordinates {{{' '.join(f'({LAB[m]},{key(R(m, HEAD[m], v)):.4f})' for m in NETS)}}};"
                   f"\\addlegendentry{{{VLAB[v]}}}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ figures from the analysis
def copy_filtered_images():
    for m in NETS:
        for k in ["delta_vs_saturation_by_kernel_size", "NDE_NIE_TE_bootstrap"]:
            name = f"mediation_summary_{m}_pr_{HEAD[m]}_filtered_dense_saturation_{k}.pdf"
            shutil.copy(f"{ROOT}/summary_mediation/images/{name}", f"{OUT_DIR}/images/{name}")


ALL_IMG = {"resnet50": "images/mediation_lr_sweep_resnet50_pr_0.9_dense_saturation_",
           "vgg19": "images/mediation_lr_sweep_vgg19_pr_0.9_dense_saturation_",
           "resnet18": "images/mediation_dirac_resnet18_lr_sweep_resnet18_pr_0.9_dense_saturation_",
           "diracnet50": "images/mediation_diracnet50_high_pr_pr_0.99_dense_saturation_",
           "diracnet50_0.9": "images/mediation_diracnet50_high_pr_pr_0.9_dense_saturation_"}


def fig_pair(key, m, pr, caption, label, filtered=False):
    base = (f"images/mediation_summary_{m}_pr_{pr}_filtered_dense_saturation_" if filtered else ALL_IMG[key])
    return f"""\\begin{{figure}}[htbp]
\\centering
\\begin{{subfigure}}{{0.49\\textwidth}}\\includegraphics[width=\\linewidth]{{{base}delta_vs_saturation_by_kernel_size.pdf}}\\caption{{$\\Delta$ against standardized dense saturation, one colour per RF level, interaction-model fit.}}\\end{{subfigure}}\\hfill
\\begin{{subfigure}}{{0.49\\textwidth}}\\includegraphics[width=\\linewidth]{{{base}NDE_NIE_TE_bootstrap.pdf}}\\caption{{NDE, NIE and TE for RF 1 $\\to$ RF 4: bootstrap median and 95\\% interval, three outcome models.}}\\end{{subfigure}}
\\caption{{{caption}}}\\label{{{label}}}
\\end{{figure}}"""


# ------------------------------------------------------------------------------------------------ document
DOC = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,bm}
\usepackage{booktabs,multirow,array,tabularx}
\usepackage[table]{xcolor}
\usepackage{graphicx}
\usepackage{adjustbox}
\usepackage{caption,subcaption}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,shapes.geometric,fit,backgrounds,decorations.pathreplacing}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{algorithm,algpseudocode}
\usepackage[colorlinks=true,linkcolor=cNavy,citecolor=cNavy,urlcolor=cNavy]{hyperref}
\usepackage{cleveref}

\definecolor{cR50}{HTML}{3E5C9A}
\definecolor{cR18}{HTML}{D9693A}
\definecolor{cVGG}{HTML}{B5487A}
\definecolor{cDIR}{HTML}{1B7F79}
\definecolor{cNavy}{HTML}{17324D}
\definecolor{cGrey}{HTML}{B8C7D3}
\definecolor{cSlate}{HTML}{5B6C8F}
\definecolor{headrow}{HTML}{EEF3F6}
\colorlet{cNDE}{cR18}
\colorlet{cNIE}{cDIR}
\colorlet{cTE}{cNavy}

\tikzset{
  var/.style={draw=cNavy, very thick, rounded corners=4pt, fill=headrow, minimum width=2.9cm, minimum height=1.1cm, align=center, font=\small},
  stepbox/.style={draw=cNavy, thick, rounded corners=3pt, fill=headrow, text width=3.3cm, minimum height=1.25cm, align=center, font=\footnotesize},
  arr/.style={-{Stealth[length=3mm]}, very thick},
  lab/.style={font=\footnotesize, inner sep=1pt},
}
\pgfplotsset{
  prplot/.style={width=0.5\textwidth, height=5.6cm, xlabel={pruning rate}, symbolic x coords={0.7,0.8,0.9,0.95,0.97,0.99}, xtick={0.7,0.8,0.9,0.95,0.97,0.99},
    tick label style={font=\footnotesize}, label style={font=\footnotesize}, legend style={font=\scriptsize, at={(0.02,0.02)}, anchor=south west, draw=none, fill=white, fill opacity=0.8, text opacity=1},
    grid=major, grid style={gray!20}},
}
\newcommand{\NDE}{\mathrm{NDE}}
\newcommand{\NIE}{\mathrm{NIE}}
\newcommand{\TE}{\mathrm{TE}}
\newcommand{\GD}{\mathrm{GD}}
\renewcommand{\arraystretch}{1.15}

\title{Does saturation mediate the effect of kernel size on prunability?\\[2pt]
\large Mediation and dominance analysis for ResNet-50, ResNet-18, VGG-19 and DiracNet-50\\ with dense-model saturation as the mediator}
\author{}
\date{}

\begin{document}
\maketitle

\begin{abstract}
Larger kernels (higher receptive-field level) make the four CIFAR-10 networks studied here lose less accuracy under one-shot global magnitude pruning, and larger kernels also give lower saturation. This report asks whether the kernel-size effect on the accuracy loss $\Delta$ runs \emph{through} saturation (an indirect effect) or \emph{beside} it (a direct effect). Saturation is that of the dense, unpruned model at the checkpoint epoch, and a 17-value learning-rate sweep makes saturation vary within each kernel size. The kernel-size effect is split into natural direct and indirect effects (NDE, NIE) with three outcome models and a stratified bootstrap, and the explained variance in $\Delta$ is split between the two predictors by dominance analysis. At pruning rate 0.9 saturation carries most or all of the kernel-size effect in ResNet-50 (NIE\,/\,TE @@ratios(R('resnet50','0.9'))@@, @@dom(R('resnet50','0.9'))@@ of the explained variance) and ResNet-18 (@@ratios(R('resnet18','0.9'))@@, @@dom(R('resnet18','0.9'))@@). VGG-19 looks mostly direct with all runs (@@dom(R('vgg19','0.9'))@@), but that is a chance floor: once the @@nch(R('vgg19','0.9'))@@ collapsed runs are removed it is mediated like the residual networks (@@ratios(R('vgg19','0.9','filtered'))@@, @@dom(R('vgg19','0.9','filtered'))@@). DiracNet-50 shows no mediation up to pruning rate 0.97, because pruning never removes the identity built into its kernels and $\Delta$ stays small; at 0.99 saturation carries the effect there too (@@ratios(R('diracnet50','0.99'))@@, @@dom(R('diracnet50','0.99'))@@).
\end{abstract}

\tableofcontents
\clearpage

%==========================================================================================================
\section{Summary of the results}\label{sec:summary}

\Cref{tab:headline-all,tab:headline-filtered} give the headline result for each network: pruning rate 0.9 for ResNet-50, ResNet-18 and VGG-19, and 0.99 for DiracNet-50 (\cref{sec:dirac} explains why). The first table uses every run; the second removes collapsed runs (pruned accuracy $\le 11\%$, i.e.\ at chance on CIFAR-10) and undertrained runs (learning rate $<0.003$). \Cref{fig:summary-bars} compares four run sets, and \cref{sec:pr} covers the other pruning rates.

\begin{table}[htbp]
\centering\footnotesize
\caption{Headline results, \textbf{all runs}. TE, NDE and NIE are for RF 1 $\to$ RF 4 from the additive outcome model, with 95\% bootstrap intervals; NIE\,/\,TE is given for the three outcome models (additive / interaction / interaction $+\,x^2$). Coll.\ = collapsed runs; med.\ $R^2$ = $R^2$ of the mediator model; sat.\ dom.\ = saturation's share of the explained variance in $\Delta$ (general dominance, \cref{sec:dominance}).}\label{tab:headline-all}
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrlllcr}
\toprule
Network & PR & $n$ & coll. & med.\ $R^2$ & TE & NDE & NIE & NIE\,/\,TE & sat.\ dom. \\
\midrule
@@table_overview('all')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{Headline results, \textbf{both filters}: pruned accuracy $>11\%$ and $\mathrm{lr}\ge 0.003$. Same columns as \cref{tab:headline-all}.}\label{tab:headline-filtered}
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrlllcr}
\toprule
Network & PR & $n$ & coll. & med.\ $R^2$ & TE & NDE & NIE & NIE\,/\,TE & sat.\ dom. \\
\midrule
@@table_overview('filtered')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[ybar, width=0.49\textwidth, height=5.6cm, bar width=5pt, symbolic x coords={ResNet-50,ResNet-18,VGG-19,DiracNet-50}, xtick=data,
  ymin=0, ymax=100, ylabel={saturation dominance (\%)}, tick label style={font=\scriptsize}, label style={font=\footnotesize},
  legend style={font=\scriptsize, at={(0.5,-0.2)}, anchor=north, legend columns=2, draw=none}, enlarge x limits=0.15, grid=major, grid style={gray!20},
  title={\footnotesize Share of explained variance in $\Delta$ going to saturation}]
@@runset_bars(lambda r: r['dominance']['scaled_saturation']['pct'])@@
\end{axis}
\end{tikzpicture}\hfill
\begin{tikzpicture}
\begin{axis}[ybar, width=0.49\textwidth, height=5.6cm, bar width=5pt, symbolic x coords={ResNet-50,ResNet-18,VGG-19,DiracNet-50}, xtick=data,
  ymin=0, ylabel={NIE\,/\,TE}, tick label style={font=\scriptsize}, label style={font=\footnotesize},
  legend style={font=\scriptsize, at={(0.5,-0.2)}, anchor=north, legend columns=2, draw=none}, enlarge x limits=0.15, grid=major, grid style={gray!20},
  title={\footnotesize NIE\,/\,TE, interaction model}]
@@runset_bars(lambda r: r['effects']['interaction']['NIE / TE']['est'])@@
\end{axis}
\end{tikzpicture}
\caption{Headline pruning rate (0.9; DiracNet-50 0.99) for the four run sets of \cref{fig:runsets}: all runs, only the learning-rate filter, only the chance filter, and both. Removing collapsed runs is what changes VGG-19; DiracNet-50 is mediated in every run set.}\label{fig:summary-bars}
\end{figure}

\paragraph{Main findings.}
\begin{enumerate}
\item \textbf{Residual networks.} In ResNet-50 and ResNet-18 the indirect effect through saturation is negative, clearly non-zero and close to the total effect at pruning rate 0.9, and saturation takes @@dom(R('resnet50','0.9'))@@ and @@dom(R('resnet18','0.9'))@@ of the explained variance in $\Delta$. Within every RF level, more saturated runs lose more accuracy (\cref{tab:within-all}).
\item \textbf{VGG-19 and the chance floor.} With all runs the additive model calls VGG-19 mostly direct (NIE\,/\,TE @@g('vgg19','0.9','all','additive','NIE / TE')@@) while the interaction models call it mediated (@@g('vgg19','0.9','all','interaction','NIE / TE')@@, @@g('vgg19','0.9','all','interaction + x^2','NIE / TE')@@). The disagreement comes from @@nch(R('vgg19','0.9'))@@ collapsed runs, nearly all at RF 1--2, whose $\Delta$ is pinned at the chance ceiling (\cref{fig:ceiling}). Without them VGG-19 is mediated in all three models, but only @@R('vgg19','0.9','filtered')['n_by_rf']['1']@@ RF 1 and @@R('vgg19','0.9','filtered')['n_by_rf']['2']@@ RF 2 runs remain.
\item \textbf{DiracNet-50.} Up to pruning rate 0.97 the kernel-size effect is direct and the indirect effect is zero or of the opposite sign; saturation is almost fixed by kernel size (mediator $R^2$ @@f(R('diracnet50','0.9')['R2']['mediator'],2,False)@@). Pruning only ever removes learned weights, never the identity inside each kernel (\cref{sec:dirac}), so $\Delta$ stays small and follows how much learned weight survives. At 0.99 saturation mediates the effect as in the other networks.
\item \textbf{Other pruning rates.} The residual-network result holds at 0.7 and 0.8, where the total effect is small and a positive direct effect offsets part of the indirect one (NIE\,/\,TE above 1). VGG-19's saturation share falls from @@dom(R('vgg19','0.7'))@@ at 0.7 to @@dom(R('vgg19','0.9'))@@ at 0.9 as more runs collapse (\cref{sec:pr}).
\end{enumerate}

%==========================================================================================================
\section{Experimental design}\label{sec:design}

\paragraph{Networks and training.} Four CIFAR-10 architectures, each at receptive-field (RF) levels 1--4; the RF level sets the kernel size, $k=\text{RF level}+1\in\{2,3,4,5\}$. Each network and RF level is trained with SGD (momentum 0.9, weight decay $5\cdot10^{-4}$, cosine schedule, 100 epochs) at 17 learning rates, $\mathrm{lr}\in\{0.0001, 0.001, 0.003, 0.005, 0.007, 0.01, 0.02, \dots, 0.1, 0.15, 0.2\}$, with about three seeds each: 204 checkpoints per network (208 for VGG-19). The best-test-accuracy checkpoint of each run is kept.

\begin{table}[htbp]
\centering\small
\caption{The four networks. Parameters at RF level 1.}\label{tab:nets}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lllrr}
\toprule
Network & Skip connections & Identity path & Conv layers & Parameters \\
\midrule
\textcolor{cR50}{\textbf{ResNet-50}} & yes (bottleneck blocks) & separate skip path, not pruned & 53 & 23.5\,M \\
\textcolor{cR18}{\textbf{ResNet-18}} & yes (basic blocks) & separate skip path, not pruned & 20 & 11.2\,M \\
\textcolor{cVGG}{\textbf{VGG-19}} & no & none & 16 & 20.0\,M \\
\textcolor{cDIR}{\textbf{DiracNet-50}} & no & inside each conv kernel, pruned with it & 49 & 32.5\,M \\
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{figure}[htbp]
\centering
\begin{adjustbox}{max width=\textwidth}\begin{tikzpicture}[font=\footnotesize, blk/.style={draw, thick, rounded corners=2pt, minimum width=1.9cm, minimum height=0.6cm, fill=white}]
% ResNet
\begin{scope}[local bounding box=resnet]
\node[font=\small\bfseries, text=cR50] at (1.2,3.2) {ResNet-50 / ResNet-18};
\node[blk] (r1) at (1.2,2.2) {conv, BN, ReLU};
\node[blk] (r2) at (1.2,1.2) {conv, BN};
\node[circle, draw, thick, inner sep=1pt] (rp) at (1.2,0.3) {$+$};
\draw[arr, cR50] (1.2,2.85) -- (r1); \draw[arr, cR50] (r1) -- (r2); \draw[arr, cR50] (r2) -- (rp); \draw[arr, cR50] (rp) -- (1.2,-0.2);
\draw[arr, cR50, dashed] (1.2,2.65) -- (-0.1,2.65) -- (-0.1,0.3) -- (rp);
\node[align=center, text width=3.4cm, anchor=north] at (1.2,-0.3) {$y=x+F(x)$\\[1pt]identity on a separate path:\\pruning only thins $F$};
\end{scope}
% VGG
\begin{scope}[xshift=5.2cm]
\node[font=\small\bfseries, text=cVGG] at (1.2,3.2) {VGG-19};
\node[blk] (v1) at (1.2,2.2) {conv, BN, ReLU};
\node[blk] (v2) at (1.2,1.2) {conv, BN, ReLU};
\draw[arr, cVGG] (1.2,2.85) -- (v1); \draw[arr, cVGG] (v1) -- (v2); \draw[arr, cVGG] (v2) -- (1.2,-0.2);
\node[align=center, text width=3.4cm, anchor=north] at (1.2,-0.3) {$y=\mathrm{ReLU}(\mathrm{BN}(W*x))$\\[1pt]no identity: pruning can\\cut the whole signal};
\end{scope}
% Dirac
\begin{scope}[xshift=10.4cm]
\node[font=\small\bfseries, text=cDIR] at (1.2,3.2) {DiracNet-50};
\node[blk, minimum width=2.6cm] (d1) at (1.2,2.2) {conv with $K=\alpha\delta+\beta\hat W$};
\node[blk] (d2) at (1.2,1.2) {BN, ReLU};
\draw[arr, cDIR] (1.2,2.85) -- (d1); \draw[arr, cDIR] (d1) -- (d2); \draw[arr, cDIR] (d2) -- (1.2,-0.2);
\node[align=center, text width=3.6cm, anchor=north] at (1.2,-0.3) {$y=\mathrm{ReLU}(\mathrm{BN}(K*x))$\\[1pt]identity $\delta$ inside every kernel,\\ranked with the learned weights};
\end{scope}
\end{tikzpicture}\end{adjustbox}
\caption{Where the identity lives. ResNets carry it on a separate skip path that pruning never touches; VGG-19 has none; DiracNet-50 builds it into each $3\times3$ kernel, so it competes with the learned weights in the same global magnitude ranking (\cref{sec:dirac}).}\label{fig:identity-arch}
\end{figure}

\paragraph{Pruning and the outcome.} Each checkpoint is pruned once (no fine-tuning) with global unstructured L1-magnitude pruning at rate $p$ (the stem convolution and the classifier are excluded). DiracNet-50 kernels are first folded into plain convolutions (\cref{sec:dirac}). The outcome is the accuracy loss relative to the dense accuracy,
\begin{equation}
\Delta=\frac{\mathrm{acc}_{\text{dense}}-\mathrm{acc}_{\text{pruned}}}{\mathrm{acc}_{\text{dense}}}\in[0,1),\qquad
\Delta_{\text{chance}}=1-\frac{10}{\mathrm{acc}_{\text{dense}}}\approx 0.89 \text{ for } \mathrm{acc}_{\text{dense}}\approx 91\%,
\label{eq:delta}\end{equation}
where $\Delta_{\text{chance}}$ is the ceiling a run reaches when pruning drives it to chance level (10\% on CIFAR-10).

\paragraph{The mediator: dense saturation.} The saturation of a layer is the share of its units in the saturated region of the activation, recorded on the training set during training; the network value is the depth-scaled mean over layers. The mediator $x$ is this value for the \emph{dense} model at the epoch of the saved checkpoint (matched by test accuracy in the training log; every checkpoint matched exactly). It is the same at every pruning rate.

\paragraph{Run sets.} Two kinds of run can distort the analysis: \emph{collapsed} runs, pruned to chance (pruned accuracy $\le 11\%$), whose $\Delta$ sits at the ceiling of \cref{eq:delta} whatever their saturation; and \emph{undertrained} runs, the two smallest learning rates (0.0001, 0.001), whose dense accuracy is far below the others (about 28\% and 72\% for DiracNet-50). \Cref{fig:runsets} defines the four run sets used; \cref{tab:counts} gives their sizes.

\begin{figure}[htbp]
\centering
\begin{adjustbox}{max width=\textwidth}\begin{tikzpicture}[font=\footnotesize]
\fill[cGrey!35] (0,0) rectangle (2.2,3);
\fill[cR18!25] (2.2,0) rectangle (8,1);
\fill[cDIR!12] (2.2,1) rectangle (8,3);
\draw[thick] (0,0) rectangle (8,3);
\draw[thick, dashed] (2.2,0) -- (2.2,3);
\draw[thick, dashed] (0,1) -- (8,1);
\node[align=center] at (1.1,2) {undertrained\\$\mathrm{lr}<0.003$};
\node[align=center] at (1.1,0.5) {undertrained\\and collapsed};
\node[align=center] at (5.1,0.5) {collapsed: pruned acc.\ $\le 11\%$, $\Delta\approx\Delta_{\text{chance}}$};
\node[align=center, font=\small\bfseries, text=cNavy] at (5.1,2) {both filters keep these runs};
\node[below] at (4,-0.1) {learning rate (17 values, 0.0001 \dots 0.2) $\longrightarrow$};
\node[rotate=90, above] at (-0.15,1.5) {pruned accuracy $\longrightarrow$};
\node[draw, rounded corners, fill=white, text width=5.2cm, align=left, anchor=west] at (8.5,1.5) {
\textbf{all runs}: everything\\[2pt]
\textbf{lr filter only}: drop the left column\\[2pt]
\textbf{chance filter only}: drop the bottom row\\[2pt]
\textbf{both filters}: keep the top-right block};
\end{tikzpicture}\end{adjustbox}
\caption{The four run sets. ``Filtered'' in the text and tables means both filters.}\label{fig:runsets}
\end{figure}

\begin{table}[htbp]
\centering\small
\caption{Runs per RF level (1/2/3/4) at the headline pruning rate: all runs, collapsed runs, undertrained runs, and runs kept by both filters.}\label{tab:counts}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llllrl}
\toprule
Network & PR & runs per RF & collapsed per RF & undertrained & kept (both filters) \\
\midrule
@@table_counts()@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

%==========================================================================================================
\section{Mediation framework}\label{sec:method}

\subsection{Variables and the causal diagram}
For run $i$ let $y_i$ be the kernel size (the exposure), $x_i$ the dense saturation (the mediator) and $\Delta_i$ the scaled accuracy loss (the outcome). Kernel size and saturation are standardized within each network, pruning rate and run set,
\begin{equation}
y_i=\frac{k_i-\bar k}{s_k},\qquad x_i=\frac{\sigma_i-\bar\sigma}{s_\sigma},
\end{equation}
where $k_i=\text{RF level}_i+1$ and $\sigma_i$ is the raw saturation. The learning rate is \emph{not} a predictor: it is the source of variation that lets saturation move at a fixed kernel size. The question is how much of the effect of kernel size on $\Delta$ travels along the path $y\to x\to\Delta$ (\cref{fig:dag}), the classic mediation question \cite{baronkenny1986,mackinnon2008}.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[node distance=1.4cm and 2.4cm]
\node[var] (x) {\textbf{Saturation} $x$\\[-1pt]{\scriptsize\color{cSlate} the mediator}};
\node[var, below left=1.6cm and 1.6cm of x] (y) {\textbf{Kernel size} $y$\\[-1pt]{\scriptsize\color{cSlate} RF level 1 $\to$ 4}};
\node[var, below right=1.6cm and 1.6cm of x] (d) {\textbf{Accuracy loss} $\Delta$\\[-1pt]{\scriptsize\color{cSlate} after pruning}};
\draw[arr, cNIE] (y) -- node[lab, above left] {$a$} (x);
\draw[arr, cNIE] (x) -- node[lab, above right] {$b_x$ (\,$+\,b_{xy}y$, $+\,b_{x^2}x$\,)} (d);
\draw[arr, cNDE] (y) -- node[lab, below] {$b_y$ (\,$+\,b_{xy}x$\,)} (d);
\node[cNIE, font=\footnotesize, align=center, above=0.15cm of x] {indirect path $y\to x\to\Delta$: NIE};
\node[cNDE, font=\footnotesize, below=0.55cm of $(y)!0.5!(d)$] {direct path $y\to\Delta$: NDE};
\node[draw=gray!50, dashed, rounded corners, font=\footnotesize, align=center, text width=2.6cm, left=0.9cm of x] (lr) {learning rate\\{\scriptsize (varied, not modelled)}};
\draw[-{Stealth}, gray, dashed, thick] (lr) -- (x);
\end{tikzpicture}
\caption{Mediation diagram. The mediator model gives the path $a$; the outcome model gives $b_x$, $b_y$ and, in the interaction models, the terms that make each path depend on the other variable. The learning rate moves saturation within a kernel size but enters no model.}\label{fig:dag}
\end{figure}

\subsection{Mediator and outcome models}
One mediator model is fitted by ordinary least squares (OLS) \cite{draper1998},
\begin{equation}
x=a_0+a\,y+\varepsilon_M, \label{eq:mediator}
\end{equation}
and three outcome models, each fitted by OLS on the same runs,
\begin{align}
\text{additive:}\quad & \Delta=b_0+b_x x+b_y y+\varepsilon, \label{eq:add}\\
\text{interaction:}\quad & \Delta=b_0+b_x x+b_y y+b_{xy}\,xy+\varepsilon, \label{eq:int}\\
\text{interaction}+x^2:\quad & \Delta=b_0+b_x x+b_y y+b_{xy}\,xy+b_{x^2}x^2+\varepsilon. \label{eq:x2}
\end{align}
Write $f(y,x)$ for the fitted outcome model without the error term. The additive model forces the saturation slope to be the same at every kernel size; the interaction lets it change with kernel size, and the $x^2$ term lets it bend, which matters when collapsed runs flatten $\Delta$ at the ceiling.

\subsection{Natural direct, indirect and total effects}\label{sec:effects}
The contrast is from the smallest to the largest kernel, $y_0=y(\text{RF }1)$ and $y_1=y(\text{RF }4)$, with $\delta_y=y_1-y_0$. The mediator model predicts the saturation at each,
\begin{equation}
x_0=a_0+a\,y_0,\qquad x_1=a_0+a\,y_1,\qquad x_1-x_0=a\,\delta_y .
\end{equation}
Following the counterfactual definitions of natural direct and indirect effects \cite{robins1992,pearl2001}, as written by VanderWeele \cite{vanderweele2009,vanderweele2015}:
\begin{align}
\NDE&=f(y_1,x_0)-f(y_0,x_0), \label{eq:nde}\\
\NIE&=f(y_1,x_1)-f(y_1,x_0), \label{eq:nie}\\
\TE&=f(y_1,x_1)-f(y_0,x_0)=\NDE+\NIE . \label{eq:te}
\end{align}
The NDE moves the kernel from RF 1 to RF 4 while holding saturation at its RF 1 value; the NIE then lets saturation move to its RF 4 value with the kernel already at RF 4 (\cref{fig:effects}). The proportion mediated is
\begin{equation}
\frac{\NIE}{\TE}\;\begin{cases}\approx 1 & \text{saturation carries the whole effect,}\\ \approx 0 & \text{saturation carries none of it,}\\ >1 \text{ or } <0 & \text{NDE and NIE have opposite signs.}\end{cases}
\end{equation}
It is only interpretable when TE is clearly non-zero \cite{mackinnon1995}; tables mark it grey when $|\TE|<0.05$.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.56\textwidth, height=6.6cm, xmin=-1.6, xmax=1.8, ymin=0, ymax=1.05, axis lines=left, xtick={-1,1}, xticklabels={$x_1$,$x_0$},
  ytick=\empty, xlabel={saturation $x$}, ylabel={$\Delta$}, label style={font=\small}, clip=false]
\addplot[domain=-1.5:1.7, very thick, cSlate] {0.25+0.22*x}; % f(y0, .)
\addplot[domain=-1.5:1.7, very thick, cNavy] {0.62+0.22*x};   % f(y1, .)
\node[font=\footnotesize, text=cSlate, anchor=west] at (axis cs:1.7,0.624) {$f(y_0,x)$, RF 1};
\node[font=\footnotesize, text=cNavy, anchor=west] at (axis cs:1.7,0.994) {$f(y_1,x)$, RF 4};
\addplot[only marks, mark=*, mark size=2.5pt, black] coordinates {(1,0.47) (1,0.84) (-1,0.40)};
\node[font=\scriptsize, anchor=north west] at (axis cs:1.02,0.47) {$f(y_0,x_0)$};
\node[font=\scriptsize, anchor=south west] at (axis cs:1.02,0.85) {$f(y_1,x_0)$};
\node[font=\scriptsize, anchor=north east] at (axis cs:-1.02,0.39) {$f(y_1,x_1)$};
\draw[-{Stealth}, very thick, cNDE] (axis cs:1,0.48) -- node[right, font=\footnotesize] {NDE} (axis cs:1,0.83);
\draw[-{Stealth}, very thick, cNIE] (axis cs:0.97,0.835) -- node[above, font=\footnotesize, sloped] {NIE} (axis cs:-0.97,0.405);
\draw[-{Stealth}, very thick, cTE, dashed] (axis cs:0.97,0.465) -- node[below, font=\footnotesize, sloped] {TE $=$ NDE $+$ NIE} (axis cs:-0.97,0.398);
\draw[dotted, gray] (axis cs:1,0) -- (axis cs:1,0.47); \draw[dotted, gray] (axis cs:-1,0) -- (axis cs:-1,0.40);
\end{axis}
\end{tikzpicture}\hfill
\begin{minipage}[b]{0.36\textwidth}\footnotesize
\textcolor{cTE}{\textbf{TE}}: move the kernel from RF 1 to RF 4 and let saturation follow, $f(y_1,x_1)-f(y_0,x_0)$.\\[6pt]
\textcolor{cNDE}{\textbf{NDE}}: move the kernel, hold saturation at its RF 1 value, $f(y_1,x_0)-f(y_0,x_0)$.\\[6pt]
\textcolor{cNIE}{\textbf{NIE}}: keep the kernel at RF 4 and move saturation from its RF 1 to its RF 4 value, $f(y_1,x_1)-f(y_1,x_0)$.\\[6pt]
Here larger kernels lower saturation ($x_1<x_0$) and lower saturation lowers $\Delta$, so the NIE is negative while the NDE is positive: an example with $\NIE/\TE>1$.
\end{minipage}
\caption{Schematic of the three effects for an additive outcome model (parallel lines). With an interaction the two lines have different slopes, and the NDE depends on where it is evaluated ($x_0$).}\label{fig:effects}
\end{figure}

\paragraph{Closed forms.} Substituting \cref{eq:add,eq:int,eq:x2} into \cref{eq:nde,eq:nie} gives the regression-based estimators of \cite{valeri2013,vanderweele2015}
\begin{align}
\text{additive:}\quad & \NDE=b_y\,\delta_y, \qquad \NIE=b_x(x_1-x_0)=a\,b_x\,\delta_y, \qquad \TE=(b_y+a\,b_x)\,\delta_y, \label{eq:cf-add}\\
\text{interaction:}\quad & \NDE=(b_y+b_{xy}x_0)\,\delta_y, \qquad \NIE=(b_x+b_{xy}y_1)(x_1-x_0), \label{eq:cf-int}\\
\text{interaction}+x^2:\quad & \NDE=(b_y+b_{xy}x_0)\,\delta_y, \qquad \NIE=(b_x+b_{xy}y_1)(x_1-x_0)+b_{x^2}\,(x_1^2-x_0^2). \label{eq:cf-x2}
\end{align}
In the additive model the NIE is the classic product of paths $a\,b_x$ \cite{baronkenny1986}, and because the mediator and outcome models are fitted by OLS on the same runs, $b_y+a\,b_x$ equals the slope $c$ of the total-effect regression $\Delta=c_0+c\,y$, so $\TE=c\,\delta_y$ exactly \cite{mackinnon1995}. In the interaction models the direct path depends on the saturation level ($b_{xy}x_0$) and the indirect path on the kernel size ($b_{xy}y_1$); the $x^2$ term does not change the NDE because it cancels at fixed $x_0$.

\paragraph{Invariance to standardization.} The effects are differences of fitted values at the two kernel sizes. An affine change of $x$ or $y$ ($x\mapsto\alpha x+\beta$) maps the regressors $\{1,x,y,xy,x^2\}$ into their own span, so the OLS fitted values, and with them NDE, NIE, TE, every $R^2$ and the dominance shares, do not depend on how $x$ and $y$ are standardized. This is why the numbers agree whether the variables are standardized per network or over two networks together.

\subsection{Bootstrap intervals}\label{sec:bootstrap}
\begin{algorithm}[htbp]
\caption{Stratified bootstrap for NDE, NIE, TE and NIE\,/\,TE (one outcome model).}\label{alg:boot}
\begin{algorithmic}[1]
\State Fit \cref{eq:mediator} and the outcome model on the data; compute the point estimates $\hat\theta=(\NDE,\NIE,\TE,\NIE/\TE)$
\For{$b=1,\dots,B$ \quad ($B=2000$, seed 0)}
  \State Resample runs with replacement \textbf{within each RF level}, keeping its number of runs $n_k$
  \State Refit the mediator and the outcome model on the resample; recompute $x_0,x_1$ and $\theta^{*}_b$ from \cref{eq:nde,eq:nie,eq:te}
\EndFor
\State 95\% interval: $[q_{0.025}(\theta^*),\,q_{0.975}(\theta^*)]$; figure dot: median of $\theta^*$
\State Two-sided bootstrap $p$-value: $p=\min\{1,\,2\min(\Pr[\theta^*\le 0],\Pr[\theta^*\ge 0])\}$
\end{algorithmic}
\end{algorithm}

This is the nonparametric bootstrap \cite{efron1979,efron1993} with percentile intervals, the standard way to put intervals on indirect effects \cite{shrout2002,preacher2008}, in its stratified form \cite{davison1997}. Stratifying by RF level keeps all four kernel sizes, and their sample sizes, in every resample, so the contrast RF 1 $\to$ RF 4 is always defined. The tables report the estimate on the original data; the figures plot the bootstrap median, which can differ slightly.

\begin{figure}[htbp]
\centering
\begin{adjustbox}{max width=\textwidth}\begin{tikzpicture}[node distance=0.55cm]
\node[stepbox] (s1) {\textbf{1 Resample}\\runs within each RF level, $n_k$ kept};
\node[stepbox, right=of s1] (s2) {\textbf{2 Refit}\\$x\sim y$ and the outcome model};
\node[stepbox, right=of s2] (s3) {\textbf{3 Compute}\\$x_0,x_1$; NDE, NIE, TE};
\node[stepbox, right=of s3] (s4) {\textbf{4 Summarize}\\median, 2.5--97.5\% percentiles};
\draw[arr, cNavy] (s1) -- (s2); \draw[arr, cNavy] (s2) -- (s3); \draw[arr, cNavy] (s3) -- (s4);
\draw[arr, cNavy, rounded corners] (s3.south) -- ++(0,-0.55) -| node[pos=0.25, below, font=\footnotesize] {repeat $B=2000$ times} (s1.south);
\begin{scope}[shift={($(s3.south)+(-0.6,-3.9)$)}, xscale=1.7]
\draw[gray] (-0.2,1.2) -- (3.4,1.2) node[right, font=\scriptsize] {0};
\foreach \m/\x in {additive/0.4,interaction/1.6,{int.$+x^2$}/2.8} {\node[font=\scriptsize] at (\x,-0.2) {\m};}
\foreach \x/\a/\b/\c in {0.4/1.25/1.05/1.4, 1.6/1.55/1.35/1.8, 2.8/1.2/1.0/1.4} {
  \draw[cNDE, thick] (\x-0.25,\b) -- (\x-0.25,\c); \fill[cNDE] (\x-0.25,\a) circle (1.6pt);}
\foreach \x/\a/\b/\c in {0.4/0.55/0.35/0.75, 1.6/0.3/0.0/0.55, 2.8/0.45/0.2/0.7} {
  \draw[cNIE, thick] (\x,\b) -- (\x,\c); \fill[cNIE] (\x,\a) circle (1.6pt);}
\foreach \x/\a/\b/\c in {0.4/0.6/0.4/0.8, 1.6/0.65/0.45/0.85, 2.8/0.45/0.2/0.65} {
  \draw[cTE, thick] (\x+0.25,\b) -- (\x+0.25,\c); \fill[cTE] (\x+0.25,\a) circle (1.6pt);}
\node[font=\scriptsize, align=left, anchor=west] at (3.5,0.6) {\textcolor{cNDE}{$\bullet$} NDE\\\textcolor{cNIE}{$\bullet$} NIE\\\textcolor{cTE}{$\bullet$} TE};
\end{scope}
\node[font=\footnotesize, text width=7.2cm, align=left, anchor=north west] at ($(s1.south west)+(0,-1.6)$) {
Reading an effect figure: one group per outcome model; dot $=$ bootstrap median, bar $=$ 95\% interval. An interval that excludes 0 means the effect is clearly non-zero; an NIE close to the TE means saturation carries the effect.};
\end{tikzpicture}\end{adjustbox}
\caption{The bootstrap behind the NDE\,/\,NIE\,/\,TE figures (schematic; real figures in \cref{sec:results}).}\label{fig:bootstrap}
\end{figure}

\subsection{Dominance analysis}\label{sec:dominance}
The effects say \emph{which path} the kernel-size effect takes; dominance analysis \cite{budescu1993} says \emph{how much of the variation} in $\Delta$ each predictor accounts for. With two predictors it needs three OLS fits of $\Delta$ on the same runs, $\Delta\sim x$, $\Delta\sim y$ and $\Delta\sim x+y$ (the additive model), with coefficients of determination $R^2_x$, $R^2_y$ and $R^2_{xy}$. Then
\begin{align}
U_x&=R^2_{xy}-R^2_y,\qquad U_y=R^2_{xy}-R^2_x &&\text{(unique $R^2$)}\\
S&=R^2_x+R^2_y-R^2_{xy} &&\text{(shared $R^2$)}\\
\GD_x&=\tfrac12\bigl(R^2_x+U_x\bigr)=U_x+\tfrac12 S &&\text{(general dominance)}\\
\GD_y&=\tfrac12\bigl(R^2_y+U_y\bigr)=U_y+\tfrac12 S\\
\GD_x+\GD_y&=R^2_{xy},\qquad \text{saturation share}=\GD_x/R^2_{xy} .
\end{align}
General dominance \cite{azen2003} averages each predictor's contribution over the two orders of entry, so it splits the shared part evenly (\cref{fig:dominance}). The unique contribution is tested with the partial $F$-test of the predictor added last \cite{draper1998}. $S$ can be negative (suppression \cite{conger1974}: together the predictors explain more than the sum of their parts), which happens for DiracNet-50 at low pruning rates. The share is about prediction, not causation; the mediation effects say which path the kernel-size effect takes.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[font=\footnotesize, x=10cm, y=1cm]
@@dominance_figure()@@
\end{tikzpicture}
\caption{Dominance analysis for ResNet-50 at pruning rate 0.9, all runs. Top: $R^2$ of the three regressions. Bottom: $R^2_{xy}$ split into the unique parts and the shared part; general dominance gives each predictor its unique part plus half of the shared part.}\label{fig:dominance}
\end{figure}

\subsection{Within-kernel slopes}
As a check that does not depend on the mediation model, $\Delta$ is regressed on standardized saturation separately inside each RF level, $\Delta=c_{0k}+c_{1k}x$ for $k=1,\dots,4$. Inside a kernel size only the learning rate (and the seed) moves saturation, so a positive $c_{1k}$ means more saturated runs lose more accuracy at the same kernel size.

%==========================================================================================================
\section{Results at pruning rate 0.9}\label{sec:results}

This section uses pruning rate 0.9 for all four networks and adds DiracNet-50 at 0.99, its headline rate.

\begin{table}[htbp]
\centering\footnotesize
\caption{Effects for RF 1 $\to$ RF 4 by outcome model, \textbf{all runs}, pruning rate 0.9 (DiracNet-50 0.99), with 95\% bootstrap intervals.}\label{tab:effects-all}
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrllll}
\toprule
Network & Outcome model & $R^2$ & NDE & NIE & TE & NIE\,/\,TE \\
\midrule
@@table_effects(HEAD,'all')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{Effects by outcome model, \textbf{both filters} (pruned accuracy $>11\%$, $\mathrm{lr}\ge0.003$).}\label{tab:effects-filtered}
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrllll}
\toprule
Network & Outcome model & $R^2$ & NDE & NIE & TE & NIE\,/\,TE \\
\midrule
@@table_effects(HEAD,'filtered')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{Dominance analysis, all runs (top) and both filters (bottom). $p$-values of the unique contributions from the partial $F$-test.}\label{tab:dominance}
\setlength{\tabcolsep}{3.5pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llrrrllrrrr}
\toprule
Network & PR & $R^2_x$ & $R^2_y$ & $R^2_{xy}$ & $U_x$ ($p$) & $U_y$ ($p$) & $S$ & $\GD_x$ & $\GD_y$ & sat.\ share \\
\midrule
\multicolumn{11}{l}{\emph{all runs}}\\
@@table_dominance(HEAD,'all')@@
\midrule
\multicolumn{11}{l}{\emph{both filters}}\\
@@table_dominance(HEAD,'filtered')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\begin{table}[htbp]
\centering\footnotesize
\caption{Within-RF slopes of $\Delta$ on standardized saturation (with the $R^2$ of each regression) and the interaction coefficient $b_{xy}$ of \cref{eq:int}, all runs. $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.}\label{tab:within-all}
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{llllllr}
\toprule
Network & PR & RF 1 & RF 2 & RF 3 & RF 4 & $b_{xy}$ \\
\midrule
@@table_within(HEAD,'all')@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

\subsection{ResNet-50}
Saturation carries the kernel-size effect. In the additive model the direct effect is zero (@@ci(R('resnet50','0.9')['effects']['additive']['NDE'])@@) and the indirect effect equals the total (@@ci(R('resnet50','0.9')['effects']['additive']['NIE'])@@ against @@ci(R('resnet50','0.9')['effects']['additive']['TE'])@@); the interaction models agree (NIE\,/\,TE @@ratios(R('resnet50','0.9'))@@). Kernel size alone explains only $R^2_y=$ @@f(R('resnet50','0.9')['dominance']['Kernel_Size']['alone'],3,False)@@ of $\Delta$, saturation alone @@f(R('resnet50','0.9')['dominance']['scaled_saturation']['alone'],3,False)@@, and kernel size adds nothing once saturation is in the model ($U_y=$ @@f(R('resnet50','0.9')['dominance']['Kernel_Size']['unique'],3,False)@@, $p=$ @@f(R('resnet50','0.9')['dominance']['Kernel_Size']['p_last'],2,False)@@): saturation takes @@dom(R('resnet50','0.9'))@@ of the explained variance. The within-RF slopes are positive and highly significant at every kernel size. The mediator $R^2$ is low (@@f(R('resnet50','0.9')['R2']['mediator'],2,False)@@), so saturation and kernel size are far from collinear and the split is well identified. With both filters the additive ratio stays at @@g('resnet50','0.9','filtered','additive','NIE / TE')@@ and saturation still takes @@dom(R('resnet50','0.9','filtered'))@@, but the interaction models move part of the effect to the direct path (@@g('resnet50','0.9','filtered','interaction','NIE / TE')@@): without collapsed runs the saturation slope is steeper at small kernels ($b_{xy}=$ @@f(R('resnet50','0.9','filtered')['interaction']['scaled_saturation:Kernel_Size']['coef'],3)@@).

@@fig_pair('resnet50','resnet50','0.9','ResNet-50, pruning rate 0.9, all runs ('+str(R('resnet50','0.9')['n'])+' runs, '+str(nch(R('resnet50','0.9')))+' collapsed).','fig:r50')@@

\subsection{ResNet-18}
The picture is the same with a small direct component: NDE @@ci(R('resnet18','0.9')['effects']['additive']['NDE'])@@, NIE @@ci(R('resnet18','0.9')['effects']['additive']['NIE'])@@, TE @@ci(R('resnet18','0.9')['effects']['additive']['TE'])@@, NIE\,/\,TE @@ratios(R('resnet18','0.9'))@@, saturation share @@dom(R('resnet18','0.9'))@@. Kernel size explains more on its own than in ResNet-50 ($R^2_y=$ @@f(R('resnet18','0.9')['dominance']['Kernel_Size']['alone'],3,False)@@) because saturation and kernel size are more correlated (mediator $R^2$ @@f(R('resnet18','0.9')['R2']['mediator'],2,False)@@), but almost all of that is shared with saturation ($U_y=$ @@f(R('resnet18','0.9')['dominance']['Kernel_Size']['unique'],3,False)@@). With both filters the additive model still gives @@g('resnet18','0.9','filtered','additive','NIE / TE')@@ while the interaction models give @@g('resnet18','0.9','filtered','interaction','NIE / TE')@@ and @@g('resnet18','0.9','filtered','interaction + x^2','NIE / TE')@@, with a strongly negative $b_{xy}$ (@@f(R('resnet18','0.9','filtered')['interaction']['scaled_saturation:Kernel_Size']['coef'],3)@@): among trained, non-collapsed runs the saturation slope is steep at RF 1 (@@f(R('resnet18','0.9','filtered')['within']['1']['slope'])@@) and nearly flat at RF 4 (@@f(R('resnet18','0.9','filtered')['within']['4']['slope'])@@), so ResNet-18 is \emph{partly} mediated.

@@fig_pair('resnet18','resnet18','0.9','ResNet-18, pruning rate 0.9, all runs ('+str(R('resnet18','0.9')['n'])+' runs, '+str(nch(R('resnet18','0.9')))+' collapsed).','fig:r18')@@

\subsection{VGG-19: the chance ceiling}\label{sec:vgg}
With all runs the outcome models disagree. The additive model puts most of the effect on the direct path (NDE @@ci(R('vgg19','0.9')['effects']['additive']['NDE'])@@, NIE @@ci(R('vgg19','0.9')['effects']['additive']['NIE'])@@, NIE\,/\,TE @@g('vgg19','0.9','all','additive','NIE / TE')@@) and kernel size dominates (saturation share @@dom(R('vgg19','0.9'))@@); the interaction models put it on the indirect path (@@g('vgg19','0.9','all','interaction','NIE / TE')@@ and @@g('vgg19','0.9','all','interaction + x^2','NIE / TE')@@). The within-RF slopes explain why: they are about zero at RF 1 and 2 (@@f(R('vgg19','0.9')['within']['1']['slope'])@@, @@f(R('vgg19','0.9')['within']['2']['slope'])@@) and large at RF 3 and 4 (@@f(R('vgg19','0.9')['within']['3']['slope'])@@, @@f(R('vgg19','0.9')['within']['4']['slope'])@@). At pruning rate 0.9, @@R('vgg19','0.9')['chance_by_rf']['1']@@ of @@R('vgg19','0.9')['n_by_rf']['1']@@ RF 1 runs and @@R('vgg19','0.9')['chance_by_rf']['2']@@ of @@R('vgg19','0.9')['n_by_rf']['2']@@ RF 2 runs collapse, so their $\Delta$ sits at the ceiling of \cref{eq:delta} whatever their saturation (\cref{fig:ceiling}). A flat cloud at small kernels and a steep one at large kernels is read by the additive model as a kernel-size jump (direct), and by the interaction models as a saturation slope extrapolated from RF 3--4 to RF 1 (indirect).

Removing the collapsed runs settles it: all three models then agree that saturation carries the effect (NIE\,/\,TE @@ratios(R('vgg19','0.9','filtered'))@@, saturation share @@dom(R('vgg19','0.9','filtered'))@@), just as in ResNet-50. The caveat is that only @@R('vgg19','0.9','filtered')['n_by_rf']['1']@@ RF 1 and @@R('vgg19','0.9','filtered')['n_by_rf']['2']@@ RF 2 runs survive, so the small-kernel end of the contrast is thin. At pruning rate 0.7, where only @@nch(R('vgg19','0.7'))@@ VGG-19 runs collapse, saturation already takes @@dom(R('vgg19','0.7'))@@ with all runs (\cref{fig:ceiling}, left).

\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.48\textwidth, height=6cm, xlabel={dense saturation (raw)}, ylabel={$\Delta$}, ymin=-0.05, ymax=1.0, title={\footnotesize VGG-19, pruning rate 0.7}, legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east, draw=none}, tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
@@ceiling_plot('0.7')@@
\addplot[dashed, gray, domain=0.05:0.42] {0.89}; \node[font=\scriptsize, gray, anchor=south west] at (axis cs:0.05,0.89) {chance ceiling};
\end{axis}
\end{tikzpicture}\hfill
\begin{tikzpicture}
\begin{axis}[width=0.48\textwidth, height=6cm, xlabel={dense saturation (raw)}, ylabel={$\Delta$}, ymin=-0.05, ymax=1.0, title={\footnotesize VGG-19, pruning rate 0.9}, legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east, draw=none}, tick label style={font=\footnotesize}, label style={font=\footnotesize}, grid=major, grid style={gray!20}]
@@ceiling_plot('0.9')@@
\addplot[dashed, gray, domain=0.05:0.42] {0.89}; \node[font=\scriptsize, gray, anchor=south west] at (axis cs:0.25,0.89) {chance ceiling};
\end{axis}
\end{tikzpicture}
\caption{The chance ceiling in VGG-19. Each point is the mean over seeds for one learning rate and RF level. At 0.7 the four RF levels largely share one rising $\Delta$--saturation curve (the few high, very saturated points are the undertrained lr 0.0001 and 0.001 runs); at 0.9 the RF 1--2 runs (and the most saturated RF 3--4 runs) pile up at $\Delta\approx0.89$, which flattens the saturation slope at small kernels and hands the explained variance to kernel size.}\label{fig:ceiling}
\end{figure}

@@fig_pair('vgg19','vgg19','0.9','VGG-19, pruning rate 0.9, all runs ('+str(R('vgg19','0.9')['n'])+' runs, '+str(nch(R('vgg19','0.9')))+' collapsed).','fig:vgg')@@
@@fig_pair('vgg19f','vgg19','0.9','VGG-19, pruning rate 0.9, both filters ('+str(R('vgg19','0.9','filtered')['n'])+' runs). The three outcome models now agree.','fig:vgg-filtered',filtered=True)@@

\subsection{DiracNet-50}
At pruning rate 0.9 there is little to explain and no mediation: the mean $\Delta$ is @@f(R('diracnet50','0.9')['mean_delta'],2,False)@@ (ResNet-50 @@f(R('resnet50','0.9')['mean_delta'],2,False)@@), no run collapses, and the indirect effect is \emph{positive} (@@ci(R('diracnet50','0.9')['effects']['additive']['NIE'])@@) against a negative total effect (@@ci(R('diracnet50','0.9')['effects']['additive']['TE'])@@), so NIE\,/\,TE is negative in every model (@@ratios(R('diracnet50','0.9'))@@). Saturation takes only @@dom(R('diracnet50','0.9'))@@ of the explained variance, and the mediator $R^2$ of @@f(R('diracnet50','0.9')['R2']['mediator'],2,False)@@ shows why: in DiracNet-50 saturation is almost a label for kernel size, so it has little variation of its own to explain $\Delta$ with. \Cref{sec:dirac} traces this to the identity inside the kernels.

At pruning rate 0.99 the picture changes: NIE @@ci(R('diracnet50','0.99')['effects']['additive']['NIE'])@@, TE @@ci(R('diracnet50','0.99')['effects']['additive']['TE'])@@, NIE\,/\,TE @@ratios(R('diracnet50','0.99'))@@ and saturation share @@dom(R('diracnet50','0.99'))@@; with both filters @@ratios(R('diracnet50','0.99','filtered'))@@ and @@dom(R('diracnet50','0.99','filtered'))@@. The ratio above 1 reflects a positive direct effect (@@ci(R('diracnet50','0.99')['effects']['additive']['NDE'])@@) that offsets part of the indirect one.

@@fig_pair('diracnet50_0.9','diracnet50','0.9','DiracNet-50, pruning rate 0.9, all runs: the NIE is positive and the TE small.','fig:dir09')@@
@@fig_pair('diracnet50','diracnet50','0.99','DiracNet-50, pruning rate 0.99, all runs ('+str(R('diracnet50','0.99')['n'])+' runs, '+str(nch(R('diracnet50','0.99')))+' collapsed): saturation now carries the kernel-size effect.','fig:dir099')@@

\subsection{Which filter matters}\label{sec:runsets}
\Cref{tab:runsets} applies each filter on its own. At the headline rate the chance filter is the one that changes the result. For ResNet-50 and VGG-19 every undertrained run is also collapsed at 0.9, so the chance filter alone gives exactly the both-filters result; the learning-rate filter alone leaves the results close to all runs (VGG-19 stays at @@dom(R('vgg19','0.9','lr_filter'))@@ with its @@nch(R('vgg19','0.9','lr_filter'))@@ collapsed runs). DiracNet-50 is mediated in every run set.

\begin{table}[htbp]
\centering\footnotesize
\caption{The four run sets at the headline pruning rate: runs, NIE\,/\,TE (additive / interaction / interaction $+\,x^2$) and saturation share.}\label{tab:runsets}
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{l rcr rcr rcr rcr}
\toprule
 & \multicolumn{3}{c}{\textcolor{cR50}{\textbf{ResNet-50}} (0.9)} & \multicolumn{3}{c}{\textcolor{cR18}{\textbf{ResNet-18}} (0.9)} & \multicolumn{3}{c}{\textcolor{cVGG}{\textbf{VGG-19}} (0.9)} & \multicolumn{3}{c}{\textcolor{cDIR}{\textbf{DiracNet-50}} (0.99)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}
Run set & $n$ & NIE\,/\,TE & dom. & $n$ & NIE\,/\,TE & dom. & $n$ & NIE\,/\,TE & dom. & $n$ & NIE\,/\,TE & dom. \\
\midrule
@@table_runsets()@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

%==========================================================================================================
\section{All pruning rates}\label{sec:pr}

\Cref{fig:pr-plots} and \cref{tab:pr-r50,tab:pr-r18,tab:pr-vgg,tab:pr-dir} repeat the analysis at every pruning rate (all runs and both filters). The headline rate is shaded.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}@@pr_plot(lambda r: r['effects']['additive']['TE']['est'], 'TE (additive), RF 1 $\\to$ 4')@@\end{tikzpicture}\hfill
\begin{tikzpicture}@@pr_plot(lambda r: r['effects']['additive']['NIE']['est'], 'NIE (additive)')@@\end{tikzpicture}\\[4pt]
\begin{tikzpicture}@@pr_plot(lambda r: r['dominance']['scaled_saturation']['pct'], 'saturation share (\\%)', 0, 100)@@\end{tikzpicture}\hfill
\begin{tikzpicture}@@pr_plot(lambda r: 100*nch(r)/r['n'], 'collapsed runs (\\%)', 0, 60)@@\end{tikzpicture}
\caption{Across pruning rates, all runs: \textcolor{cR50}{\textbf{ResNet-50}}, \textcolor{cR18}{\textbf{ResNet-18}}, \textcolor{cVGG}{\textbf{VGG-19}}, \textcolor{cDIR}{\textbf{DiracNet-50}}. The total effect grows with the pruning rate; the indirect effect is negative at every rate in ResNet-50, ResNet-18 and VGG-19 and positive in DiracNet-50 until 0.99. VGG-19's saturation share falls as its small-kernel runs collapse.}\label{fig:pr-plots}
\end{figure}

@@pr_tables()@@

\paragraph{ResNet-50.} The indirect effect is clearly negative at every rate (@@g('resnet50','0.7','all','additive','NIE')@@, @@g('resnet50','0.8','all','additive','NIE')@@, @@g('resnet50','0.9','all','additive','NIE')@@) and saturation's share is @@dom(R('resnet50','0.7'))@@, @@dom(R('resnet50','0.8'))@@ and @@dom(R('resnet50','0.9'))@@. At 0.7 and 0.8 a positive direct effect (@@g('resnet50','0.7','all','additive','NDE')@@, @@g('resnet50','0.8','all','additive','NDE')@@) offsets part of the indirect one, so the total is small and NIE\,/\,TE exceeds 1. With both filters at 0.8 the TE is about zero (@@g('resnet50','0.8','filtered','additive','TE')@@) and the ratio is not interpretable, but the NIE remains (@@g('resnet50','0.8','filtered','additive','NIE')@@).

\paragraph{ResNet-18.} At 0.7 the total effect is tiny (@@g('resnet18','0.7','all','additive','TE')@@). At 0.8 saturation carries most of it with all runs (NIE\,/\,TE @@ratios(R('resnet18','0.8'))@@, share @@dom(R('resnet18','0.8'))@@); with both filters the interaction models turn mostly direct (@@ratios(R('resnet18','0.8','filtered'))@@), the same pattern as at 0.9.

\paragraph{VGG-19.} The number of collapsed runs grows from @@nch(R('vgg19','0.7'))@@ at 0.7 to @@nch(R('vgg19','0.8'))@@ at 0.8 and @@nch(R('vgg19','0.9'))@@ at 0.9, and saturation's share falls from @@dom(R('vgg19','0.7'))@@ to @@dom(R('vgg19','0.8'))@@ and @@dom(R('vgg19','0.9'))@@. At 0.7, however, the high share depends on the undertrained runs: with both filters it is @@dom(R('vgg19','0.7','filtered'))@@ and the models disagree (@@ratios(R('vgg19','0.7','filtered'))@@). So for VGG-19 the robust statement is the one at 0.9 without collapsed runs.

\paragraph{DiracNet-50.} Up to 0.97 the indirect effect is zero or positive and saturation's share stays between @@'%.0f' % min(R('diracnet50',p)['dominance']['scaled_saturation']['pct'] for p in ['0.7','0.8','0.9','0.95','0.97'])@@\% and @@'%.0f' % max(R('diracnet50',p)['dominance']['scaled_saturation']['pct'] for p in ['0.7','0.8','0.9','0.95','0.97'])@@\%; with both filters the NIE is indistinguishable from zero and saturation adds almost nothing beyond kernel size ($U_x\le$ @@f(max(R('diracnet50',p,'filtered')['dominance']['scaled_saturation']['unique'] for p in ['0.7','0.8','0.9','0.95','0.97']),3,False)@@). At 0.7 and 0.8 the shared $R^2$ is negative (suppression): saturation alone explains @@f(R('diracnet50','0.7')['dominance']['scaled_saturation']['alone'],3,False)@@ of $\Delta$ at 0.7, but together with kernel size the two explain @@f(R('diracnet50','0.7')['R2_both'],3,False)@@. Only at 0.99 does the indirect path appear.

%==========================================================================================================
\section{DiracNet-50: why the effect needs pruning rate 0.99}\label{sec:dirac}

\subsection{Folding the Dirac kernel}
A DiracNet convolution computes $y=\mathrm{ReLU}(\mathrm{BN}(K*x))$ with the kernel
\begin{equation}
K=\alpha\,\delta+\beta\,\hat W,\qquad \hat W_o=\frac{W_o}{\lVert W_o\rVert_2},\qquad
\delta[o,i,u,v]=\begin{cases}1 & o=i,\ (u,v)=(1,1)\\ 0 & \text{otherwise}\end{cases}
\label{eq:dirac}\end{equation}
where $\alpha_o$ and $\beta_o$ are learned per output channel (initialised at 1 and 0.1) and $\delta$ is the Dirac (identity) kernel: the centre tap of channel $i\to i$ is 1, so $\delta*x=x$. Before pruning, $K$ is computed once and stored as an ordinary convolution weight (``folding''), which turns the network into a plain conv--BN--ReLU chain like VGG-19 (\cref{fig:folding}). Global magnitude pruning then ranks the identity taps and the learned weights in one list.

\begin{figure}[htbp]
\centering
\begin{adjustbox}{max width=\textwidth}\begin{tikzpicture}[font=\footnotesize, cell/.style={draw=gray, minimum size=0.5cm, inner sep=0}]
\foreach \r in {0,1,2} \foreach \c in {0,1,2} {\node[cell] at (\c*0.5,-\r*0.5) {0};}
\node[cell, fill=cDIR, text=white] at (0.5,-0.5) {\textbf{1}};
\node at (0.5,-1.45) {$\delta[i,i]$};
\foreach \r in {0,1,2} \foreach \c in {0,1,2} {\node[cell] at (2.1+\c*0.5,-\r*0.5) {0};}
\node at (2.6,-1.45) {$\delta[o,i],\ o\ne i$};
\node[font=\small\bfseries, anchor=west] at (-0.25,0.75) {The identity kernel};
\node[text width=3.3cm, align=left, anchor=north west] at (-0.25,-1.8) {One $3\times3$ kernel per (output $o$, input $i$) pair. Only the centre tap of $i\to i$ is 1: it copies the input pixel.};
\begin{scope}[xshift=4.6cm]
\node[font=\small\bfseries, anchor=west] at (0,0.75) {Train $\to$ fold $\to$ prune};
\node[stepbox, text width=3.6cm, anchor=north west] (t1) at (0,0.4) {\textbf{Training}: each forward pass builds $K=\alpha\delta+\beta\hat W$};
\node[stepbox, text width=3.6cm, below=0.3cm of t1] (t2) {\textbf{Folding}: $K$ stored as a plain conv weight; $\alpha,\beta,\delta,W$ dropped};
\node[stepbox, text width=3.6cm, below=0.3cm of t2] (t3) {\textbf{Pruning}: one global magnitude ranking of all $|K|$};
\draw[arr, cDIR] (t1) -- (t2); \draw[arr, cDIR] (t2) -- (t3);
\end{scope}
\begin{scope}[xshift=9.4cm]
\node[font=\small\bfseries, anchor=west] at (0,0.75) {After folding};
\node[anchor=north west, align=left, text width=4.6cm] at (0,0.4) {
{\Large\textcolor{cDIR}{$\approx$ @@'%.2f' % min(ID['stage_mag']['mean_abs_alpha'].values())@@--@@'%.2f' % max(ID['stage_mag']['mean_abs_alpha'].values())@@}}\\ identity taps: $K[i,i,1,1]=\alpha_i+$ a tiny learned value\\[6pt]
{\Large\textcolor{cDIR}{@@'%.4f' % min(ID['stage_mag']['median_abs_K_learned_only'].values())@@--@@'%.4f' % max(ID['stage_mag']['median_abs_K_learned_only'].values())@@}}\\ median learned weight $|\beta\hat W|$, by stage\\[6pt]
{\Large\textcolor{cDIR}{@@'%.0f' % (100*ID['summary']['identity_share_dense']['0.9'])@@\%}}\\ of the dense kernel energy on the identity taps};
\end{scope}
\end{tikzpicture}\end{adjustbox}
\caption{Folding a Dirac convolution into a plain convolution. The global pruning threshold ranges from @@'%.4f' % ID['threshold']['0.5']@@ at rate 0.5 to @@'%.4f' % ID['threshold']['0.99']@@ at 0.99, two orders of magnitude below the identity taps, so pruning only ever removes learned weights.}\label{fig:folding}
\end{figure}

\subsection{The identity survives pruning}
Reproducing the exact pruning masks of the experiments on all @@ID['n_ckpt']@@ DiracNet-50 checkpoints (\cref{fig:identity-survival}): every identity tap is kept at every pruning rate from 0.5 to 0.99, while the learned weights are kept at roughly $1-p$. A pruned DiracNet-50 therefore still passes its input through every layer, and $\Delta$ depends on how much \emph{learned} weight survives. The deep stages lose their learned weights first: at 0.99 the first stage keeps @@'%.0f' % (100*ID['stage_energy']['0.99']['0'])@@\% of its learned-weight energy, the last two @@'%.0f' % (100*ID['stage_energy']['0.99']['3'])@@\% and @@'%.0f' % (100*ID['stage_energy']['0.99']['2'])@@\%.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}
\begin{axis}[width=0.48\textwidth, height=5.8cm, xlabel={pruning rate}, ylabel={fraction kept}, symbolic x coords={0.5,0.6,0.7,0.8,0.9,0.95,0.97,0.99}, xtick=data, ymin=0, ymax=1.05,
  tick label style={font=\scriptsize}, label style={font=\footnotesize}, legend style={font=\scriptsize, at={(0.98,0.6)}, anchor=east, draw=none, fill=white, fill opacity=0.8, text opacity=1}, grid=major, grid style={gray!20}]
@@identity_plot()@@
\end{axis}
\end{tikzpicture}\hfill
\begin{tikzpicture}
\begin{axis}[width=0.48\textwidth, height=5.8cm, xlabel={pruning rate}, ylabel={learned-weight energy kept}, symbolic x coords={0.5,0.6,0.7,0.8,0.9,0.95,0.97,0.99}, xtick=data, ymin=0, ymax=1.05,
  tick label style={font=\scriptsize}, label style={font=\footnotesize}, legend style={font=\scriptsize, at={(0.02,0.02)}, anchor=south west, draw=none}, grid=major, grid style={gray!20}]
@@stage_plot()@@
\end{axis}
\end{tikzpicture}
\caption{Identity-pruning measurements (means over checkpoints). Left: share of identity centre taps and of learned weights kept; grey, the share of identity taps whose learned value alone would clear the same threshold. Right: share of the learned weights' energy $\lVert L\odot m\rVert^2/\lVert L\rVert^2$ kept, by network stage.}\label{fig:identity-survival}
\end{figure}

\subsection{What predicts $\Delta$ instead}
\Cref{tab:identity-link} compares, at each pruning rate, how well $\Delta$ is explained by kernel size plus saturation and by kernel size plus the share of learned-weight energy kept. Up to 0.97 the learned energy kept is the better second predictor; at 0.99, when pruning has reached deep into the learned weights of every stage and $\Delta$ is large (mean @@f(R('diracnet50','0.99')['mean_delta'],2,False)@@ against @@f(R('diracnet50','0.97')['mean_delta'],2,False)@@ at 0.97), saturation takes over and the mediation of \cref{sec:results} appears.

\begin{table}[htbp]
\centering\footnotesize
\caption{DiracNet-50: identity taps and learned weights kept, and $R^2$ of $\Delta$ regressed on kernel size (ks) plus saturation (sat) or learned-weight energy kept (lek). All runs.}\label{tab:identity-link}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{lrrrrrrr}
\toprule
PR & identity kept (min) & learned kept & learned energy kept & $R^2$ ks & $R^2$ ks$+$sat & $R^2$ ks$+$lek & $R^2$ ks$+$sat$+$lek \\
\midrule
@@table_identity()@@
\bottomrule
\end{tabular}\end{adjustbox}
\end{table}

%==========================================================================================================
\section{Conclusions and caveats}\label{sec:conclusions}
\begin{itemize}
\item In ResNet-50 and ResNet-18 a larger kernel reduces the accuracy lost to pruning mainly \emph{through} lower saturation: the indirect effect is negative and clearly non-zero at every pruning rate, saturation dominates the explained variance, and more saturated runs lose more accuracy within every kernel size. ResNet-18 keeps a direct component among trained, non-collapsed runs.
\item VGG-19 behaves like the residual networks once runs pruned to chance are removed; with them, the chance ceiling flattens $\Delta$ at small kernels and the additive model attributes the effect to kernel size directly.
\item DiracNet-50 is the exception up to pruning rate 0.97. The identity inside its kernels is never pruned, $\Delta$ stays small and follows how much learned weight survives, and saturation is almost determined by kernel size. At 0.99 saturation mediates the effect as in the other networks.
\item Caveats. (i) The learning rate is left out of every model but moves saturation; it can confound the saturation--$\Delta$ link, which the natural effects assume away (no unmeasured mediator--outcome confounding \cite{imai2010,vanderweele2015}). (ii) Dense saturation is a training-time measurement at the checkpoint epoch, not a property of the pruned model. (iii) The ratio NIE\,/\,TE is unstable when TE is near zero (0.7--0.8 in several networks). (iv) After filtering, VGG-19 has few small-kernel runs.
\end{itemize}


\begin{thebibliography}{99}\small
\addcontentsline{toc}{section}{References}
\bibitem{azen2003} R.~Azen and D.~V. Budescu. The dominance analysis approach for comparing predictors in multiple regression. \emph{Psychological Methods}, 8(2):129--148, 2003.
\bibitem{baronkenny1986} R.~M. Baron and D.~A. Kenny. The moderator--mediator variable distinction in social psychological research: conceptual, strategic, and statistical considerations. \emph{Journal of Personality and Social Psychology}, 51(6):1173--1182, 1986.
\bibitem{budescu1993} D.~V. Budescu. Dominance analysis: a new approach to the problem of relative importance of predictors in multiple regression. \emph{Psychological Bulletin}, 114(3):542--551, 1993.
\bibitem{conger1974} A.~J. Conger. A revised definition for suppressor variables: a guide to their identification and interpretation. \emph{Educational and Psychological Measurement}, 34(1):35--46, 1974.
\bibitem{davison1997} A.~C. Davison and D.~V. Hinkley. \emph{Bootstrap Methods and Their Application}. Cambridge University Press, 1997.
\bibitem{draper1998} N.~R. Draper and H.~Smith. \emph{Applied Regression Analysis}. Wiley, 3rd edition, 1998.
\bibitem{efron1979} B.~Efron. Bootstrap methods: another look at the jackknife. \emph{The Annals of Statistics}, 7(1):1--26, 1979.
\bibitem{efron1993} B.~Efron and R.~J. Tibshirani. \emph{An Introduction to the Bootstrap}. Chapman \& Hall, 1993.
\bibitem{imai2010} K.~Imai, L.~Keele, and D.~Tingley. A general approach to causal mediation analysis. \emph{Psychological Methods}, 15(4):309--334, 2010.
\bibitem{mackinnon2008} D.~P. MacKinnon. \emph{Introduction to Statistical Mediation Analysis}. Lawrence Erlbaum Associates, 2008.
\bibitem{mackinnon1995} D.~P. MacKinnon, G.~Warsi, and J.~H. Dwyer. A simulation study of mediated effect measures. \emph{Multivariate Behavioral Research}, 30(1):41--62, 1995.
\bibitem{pearl2001} J.~Pearl. Direct and indirect effects. In \emph{Proceedings of the 17th Conference on Uncertainty in Artificial Intelligence (UAI)}, pages 411--420, 2001.
\bibitem{preacher2008} K.~J. Preacher and A.~F. Hayes. Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. \emph{Behavior Research Methods}, 40(3):879--891, 2008.
\bibitem{robins1992} J.~M. Robins and S.~Greenland. Identifiability and exchangeability for direct and indirect effects. \emph{Epidemiology}, 3(2):143--155, 1992.
\bibitem{shrout2002} P.~E. Shrout and N.~Bolger. Mediation in experimental and nonexperimental studies: new procedures and recommendations. \emph{Psychological Methods}, 7(4):422--445, 2002.
\bibitem{valeri2013} L.~Valeri and T.~J. VanderWeele. Mediation analysis allowing for exposure--mediator interactions and causal interpretation: theoretical assumptions and implementation with SAS and SPSS macros. \emph{Psychological Methods}, 18(2):137--150, 2013.
\bibitem{vanderweele2015} T.~J. VanderWeele. \emph{Explanation in Causal Inference: Methods for Mediation and Interaction}. Oxford University Press, 2015.
\bibitem{vanderweele2009} T.~J. VanderWeele and S.~Vansteelandt. Conceptual issues concerning mediation, interventions and composition. \emph{Statistics and Its Interface}, 2(4):457--468, 2009.
\end{thebibliography}

\appendix
\section{Notation}\label{app:notation}
\begin{adjustbox}{max width=\textwidth}\begin{tabular}{ll}
$k$ & kernel size, RF level $+1$; $y$ its standardized value (exposure)\\
$\sigma$, $x$ & dense saturation and its standardized value (mediator)\\
$\Delta$ & scaled accuracy loss $(\mathrm{acc}_{\text{dense}}-\mathrm{acc}_{\text{pruned}})/\mathrm{acc}_{\text{dense}}$ (outcome)\\
$p$ & pruning rate (fraction of weights removed)\\
$a_0,a$ & mediator model coefficients, \cref{eq:mediator}\\
$b_0,b_x,b_y,b_{xy},b_{x^2}$ & outcome model coefficients, \cref{eq:add,eq:int,eq:x2}\\
$y_0,y_1$; $x_0,x_1$ & kernel size at RF 1 and RF 4; predicted saturation at each\\
NDE, NIE, TE & natural direct, natural indirect and total effect, \cref{eq:nde,eq:nie,eq:te}\\
$R^2_x,R^2_y,R^2_{xy}$ & $R^2$ of $\Delta\sim x$, $\Delta\sim y$, $\Delta\sim x+y$\\
$U$, $S$, GD & unique $R^2$, shared $R^2$, general dominance\\
\end{tabular}\end{adjustbox}

\section{Code and data}
\begin{itemize}\small
\item Analysis: \texttt{mediation\_summary\_four\_networks.py}
\item \phantom{Analysis: }\texttt{mediation\_lr\_sweep\_all\_models.py}, \texttt{mediation\_diracnet50\_high\_pr.py}
\item Models, bootstrap, dominance: \texttt{mediation\_dirac\_resnet18.analyse}
\item \phantom{Models, bootstrap, dominance: }\texttt{learning\_rate\_sweep\_plotting.py}
\item Identity measurements: \texttt{measure\_dirac\_identity\_pruning.py}
\item Data: \texttt{lr\_sweep\_four\_models\_pruning\_saturation\_combined.csv}
\item Notebook with the same analysis: \texttt{mediation\_summary\_four\_networks.ipynb}
\item This document: \texttt{build\_mediation\_report\_tex.py}
\end{itemize}

\end{document}
"""


def dominance_figure():
    r = R("resnet50", "0.9")
    rx, ry, rb = r["dominance"]["scaled_saturation"]["alone"], r["dominance"]["Kernel_Size"]["alone"], r["R2_both"]
    ux, uy = r["dominance"]["scaled_saturation"]["unique"], r["dominance"]["Kernel_Size"]["unique"]
    sh = rx + ry - rb
    gx, gy = ux + sh / 2, uy + sh / 2
    out = []
    # three regressions
    for i, (lab, val, col) in enumerate([("$\\Delta\\sim x$", rx, "cDIR"), ("$\\Delta\\sim y$", ry, "cR50"), ("$\\Delta\\sim x+y$", rb, "cNavy")]):
        yy = 5.0 - i * 0.7
        out.append(f"\\node[anchor=east] at (0,{yy}) {{{lab}}};")
        out.append(f"\\fill[{col}!70] (0,{yy - 0.22}) rectangle ({val},{yy + 0.22});")
        out.append(f"\\node[anchor=west] at ({val},{yy}) {{$R^2={val:.3f}$}};")
    # decomposition of R2_both
    y0 = 2.2
    out.append(f"\\node[anchor=east] at (0,{y0}) {{$R^2_{{xy}}$ split}};")
    out.append(f"\\fill[cDIR!70] (0,{y0 - 0.25}) rectangle ({ux},{y0 + 0.25});")
    out.append(f"\\fill[cGrey] ({ux},{y0 - 0.25}) rectangle ({ux + sh},{y0 + 0.25});")
    out.append(f"\\fill[cR50!70] ({ux + sh},{y0 - 0.25}) rectangle ({ux + sh + uy},{y0 + 0.25});")
    out.append(f"\\node[font=\\scriptsize, text=white] at ({ux / 2},{y0}) {{unique to saturation $U_x={ux:.3f}$}};")
    out.append(f"\\draw[gray] ({ux + sh / 2},{y0 + 0.25}) -- ({ux + sh / 2},{y0 + 0.6}) node[above, font=\\scriptsize, text=black] {{shared $S={sh:.3f}$}};")
    out.append(f"\\node[font=\\scriptsize, anchor=west, align=left] at ({ux + sh + uy + 0.02},{y0}) {{unique to kernel size $U_y={uy:.3f}$\\\\$\\GD_y=U_y+S/2={gy:.3f}$ ({100 * gy / rb:.0f}\\%)}};")
    out.append(f"\\draw[decorate, decoration={{brace, amplitude=5pt, mirror}}, thick, cDIR] (0,{y0 - 0.32}) -- ({gx},{y0 - 0.32}) "
               f"node[midway, below=6pt, text=cDIR, font=\\scriptsize] {{$\\GD_x=U_x+S/2={gx:.3f}$: {100 * gx / rb:.0f}\\% of $R^2_{{xy}}$}};")
    out.append("\\draw[gray] (0,0.7) -- (0.7,0.7);")
    out.append("\\foreach \\t in {0,0.2,0.4,0.6} {\\draw[gray] (\\t,0.7) -- (\\t,0.6) node[below, font=\\scriptsize] {\\t};}")
    out.append("\\node[font=\\scriptsize, gray] at (0.35,0.1) {$R^2$};")
    return "\n".join(out)


def pr_tables():
    out = []
    for m, lab in [("resnet50", "tab:pr-r50"), ("resnet18", "tab:pr-r18"), ("vgg19", "tab:pr-vgg"), ("diracnet50", "tab:pr-dir")]:
        out.append(f"""\\begin{{table}}[htbp]
\\centering\\footnotesize
\\caption{{{net(m)} at every pruning rate. TE, NDE, NIE from the additive model; NIE\\,/\\,TE for additive / interaction / interaction $+\\,x^2$ (grey: $|\\mathrm{{TE}}|<0.05$).}}\\label{{{lab}}}
\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{adjustbox}}{{max width=\\textwidth}}\\begin{{tabular}}{{llrrlllcr}}
\\toprule
PR & run set & $n$ & coll. & TE & NDE & NIE & NIE\\,/\\,TE & sat.\\ dom. \\\\
\\midrule
{table_pr(m)}
\\bottomrule
\\end{{tabular}}\\end{{adjustbox}}
\\end{{table}}""")
    return "\n\n".join(out)


def render(text):
    ctx = dict(globals())
    return re.sub(r"@@(.+?)@@", lambda mt: str(eval(mt.group(1), ctx)), text, flags=re.S)


if __name__ == "__main__":
    copy_filtered_images()
    tex = render(DOC)
    open(OUT, "w").write(tex)
    print("wrote", OUT)
