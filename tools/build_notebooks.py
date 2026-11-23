"""tools/nb0X.py içindeki hücre tanımlarından .ipynb dosyalarını üretir."""
import sys
from pathlib import Path

import nbformat as nbf

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import nb01, nb02, nb03

for name, mod in (("01_eda", nb01), ("02_nested_cv", nb02), ("03_final_test", nb03)):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in mod.CELLS]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.write(nb, here.parent / f"{name}.ipynb")
    print("yazıldı:", name)
