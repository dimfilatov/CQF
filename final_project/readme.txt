Instructions to run the full pipeline:

1. create a conda environment:
conda create -n my_env python=3.10

2. activate conda environment:
conda activate my_env

3. change directory to the root folder with exam files

4. install required dependencies:
pip install -r requirements.txt

5a. run final_project.ipynb from jupyter notebook for the project report (contains more plots and tables than main.py, plus the markdown commentary sections). In this file main.py is called at runtime.

5. Or, alternatively run full pipeline from the root (some plots and tables are only present in the notebook):
python main.py
