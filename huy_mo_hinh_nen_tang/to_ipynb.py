import json,sys,re
src=open(sys.argv[1],encoding="utf-8").read(); cells=[]
for chunk in re.split(r'^# %%', src, flags=re.M)[1:]:
    head,_,body=chunk.partition("\n"); body=body.strip("\n")
    if "[markdown]" in head:
        md="\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append({"cell_type":"markdown","metadata":{},"source":md.splitlines(True)})
    else:
        body=body.replace('# !pip install','!pip install')
        cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":body.splitlines(True)})
json.dump({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"}},"nbformat":4,"nbformat_minor":5},open(sys.argv[2],"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(len(cells),"cells")
