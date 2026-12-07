import json,sys,urllib.request
prompt=sys.argv[1]; out=int(sys.argv[2]) if len(sys.argv)>2 else 128
body={"model":"Qwen4-35B-A3B","prompt":prompt,"max_tokens":out,"temperature":0,"ignore_eos":True}
req=urllib.request.Request("http://127.0.0.1:8000/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
d=json.load(urllib.request.urlopen(req,timeout=3600))
c=d["choices"][0]; print("out_tokens",d["usage"]["completion_tokens"]); print("text_head",repr(c["text"][:160]))
