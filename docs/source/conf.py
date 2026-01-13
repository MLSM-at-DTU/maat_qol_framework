# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
sys.path.insert(0, os.path.abspath('../..'))
sys.path.insert(0, os.path.abspath('../../generate_fast_lines_cython'))

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'MA\'AT'
copyright = '2025, DTU'
author = 'MA\'AT Contributors'
release = '0.1'

# The name for this set of Sphinx documents.  If None, it defaults to
# "<project> v<release> documentation".
html_title = 'MA\'AT'

# A shorter title for the navigation bar.  Default is the same as html_title.
html_short_title = 'MA\'AT'

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
# html_logo = "img/logo.png"

# The name of an image file (within the static path) to use as favicon of the
# docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
html_favicon = "img/icon.png"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ['sphinx.ext.autodoc', 
              'sphinx.ext.napoleon', 
              'sphinx.ext.viewcode', 
              'sphinx.ext.githubpages',
              'nbsphinx',
              'sphinx_mdinclude']

templates_path = ['_templates']
exclude_patterns = []

autodoc_member_order = 'groupwise'

autodoc_default_options = {
    'members': True,
    'special-members': '__init__',
    'undoc-members': True,
}

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'furo' #'sphinx_book_theme'
# html_theme_options = {
#     "show_toc_level": 3,
# }
# html_static_path = ['_static']

nbsphinx_execute = 'always'

myst_enable_extensions = [
    "deflist",
    "html_admonition",
    "colon_fence",
    "dollarmath",
    "amsmath",
]
