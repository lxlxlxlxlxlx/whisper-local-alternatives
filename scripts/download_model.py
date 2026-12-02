import whisper, pathlib, json, importlib.metadata as m
pathlib.Path("models").mkdir(exist_ok=True)
path=whisper._download(whisper._MODELS["turbo"],"models",False)
print("downloaded",path,flush=True)
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/environment.json").write_text(json.dumps({"model_url":whisper._MODELS["turbo"],"packages":{x.metadata["Name"]:x.version for x in m.distributions()}},indent=2))
