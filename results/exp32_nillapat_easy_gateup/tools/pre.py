import sys,datasets
from datasets import load_dataset
for s in sys.argv[1:]: load_dataset('cais/mmlu',s)
