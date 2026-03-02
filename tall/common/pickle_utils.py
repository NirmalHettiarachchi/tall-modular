import pickle


def load_pickle(path):
    with open(path, "rb") as f:
        raw = f.read()

    payloads = [raw]
    if b"\r\n" in raw:
        payloads.append(raw.replace(b"\r\n", b"\n"))

    for data in payloads:
        try:
            return pickle.loads(data)
        except (UnicodeDecodeError, TypeError, pickle.UnpicklingError):
            try:
                return pickle.loads(data, encoding="latin1")
            except (UnicodeDecodeError, TypeError, pickle.UnpicklingError):
                continue

    raise pickle.UnpicklingError("Failed to load pickle: {}".format(path))

