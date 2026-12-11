# Helper
import json, sys
from pathlib import Path
cells = []

def add_md(t): cells.append({'cell_type':'markdown','metadata':{},'source':[l+'
' for l in t.strip().split('
')]})
def add_code(t): cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':[l+'
' for l in t.strip().split('
')]})
