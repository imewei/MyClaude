import os
import sys

# Add custom extensions to path
sys.path.insert(0, os.path.abspath("_ext"))

project = "Claude Code Plugin Marketplace"
copyright = "2026, Wei Chen"
author = "Wei Chen"
version = "4.1"
release = "4.1.6"

# General configuration
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
    "plugin_directives",  # Our custom extension
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "superpowers", ".claude-progress.md"]

# Options for HTML output
html_theme = "furo"  # Using Furo as per previous setup
html_static_path = ["_static"]
html_title = "Claude Code Plugins"

# Custom styling could go here, but we'll stick to defaults for now

# Multi-version configuration
smv_tag_whitelist = r"^v\d+\.\d+\.\d+$"
smv_branch_whitelist = r"^main$"

# Options for LaTeX output: keep table cells and long inline literals inside the text block
latex_elements = {
    # hyperref flags Sphinx's own footnote patch to longtable on every build; nothing here can change it
    "passoptionstopackages": r"""
\RequirePackage{silence}
\WarningFilter{latex}{Command \LT@p@ftntext}
""",
    "preamble": r"""
\usepackage{etoolbox}
\makeatletter
\AtBeginDocument{%
  \def\NC@rewrite@T{\NC@find L}% ragged-right tabulary columns instead of justified
  \setlength{\tymin}{60pt}% no column narrower than its longest word
}
\makeatother
% table cells: smaller type, and ragged right (set at each cell paragraph, without touching \\)
\AtBeginDocument{\let\sphinxAtStartParOrig\sphinxAtStartPar}
\newcommand*{\sphinxraggedcells}{%
  \def\sphinxAtStartPar{\sphinxAtStartParOrig\rightskip=0pt plus 1fil\relax}}
\AtBeginEnvironment{tabulary}{\footnotesize\sphinxraggedcells}
\AtBeginEnvironment{tabular}{\sphinxraggedcells}
\AtBeginEnvironment{longtable}{\sphinxraggedcells}
\setlength{\emergencystretch}{3em}
% names like research-spark-orchestrator may wrap after a hyphen inside inline literals
\renewcommand*{\sphinxhyphenininlineliteral}[1]{-\allowbreak}
% ragged-right body text: paragraphs full of unbreakable literals cannot be justified cleanly
\AtBeginDocument{\raggedright}
""",
}
