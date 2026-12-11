import json

with open("d:/NCKH/search_bell.txt", "w", encoding="utf-8") as out:
    for nb in ["RP9_SOTA_V5_LDL_Supervised_Pipeline_Updated.ipynb", "RP9_Extract_Evaluation_and_Bell_Curves.ipynb"]:
        out.write(f"\n{'='*60}\nFILE: {nb}\n{'='*60}\n")
        try:
            d = json.load(open(f"d:/NCKH/{nb}", encoding="utf-8"))
            for i, c in enumerate(d["cells"]):
                src = "".join(c.get("source", []))
                if any(k in src.lower() for k in ["bell", "phân phối", "curve", "distribution", "chuông", "gauss"]):
                    out.write(f"--- Cell {i} ({c.get('cell_type')}) ---\n")
                    lines = src.split("\n")
                    out.write("\n".join(lines[:30]))
                    out.write("\n\n")
        except Exception as e:
            out.write(f"Error reading {nb}: {e}\n")

print("Searched bell curves.")
