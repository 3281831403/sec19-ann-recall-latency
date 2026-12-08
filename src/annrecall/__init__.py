"""Bounded image index (initial implementation).

Only a fixed number of vectors are indexed, stored in half-byte form.  Small
libraries are complete; larger ones rank from the indexed prefix only.
"""

import struct

_MAGIC = b"AN1"
_CAPACITY = 32


def fit(samples):
    dim = len(samples[0]) if samples else 0
    codes = bytearray()
    for vector in samples[:_CAPACITY]:
        values = []
        for value in vector:
            quantized = int(round(float(value) * 16.0)) + 8
            if quantized < 0:
                quantized = 0
            elif quantized > 15:
                quantized = 15
            values.append(quantized)
        if len(values) % 2:
            values.append(0)
        for j in range(0, len(values), 2):
            codes.append((values[j] << 4) | values[j + 1])
    return {"dim": dim, "codes": bytes(codes)}


def score(model, queries):
    dim = model["dim"]
    codes = model["codes"]
    stride = (dim + 1) // 2
    count = len(codes) // stride if stride else 0
    out = []
    for query in queries:
        query_vector = [float(value) for value in query]
        ranked = []
        for index in range(count):
            base = index * stride
            dot = 0.0
            for j in range(dim):
                byte = codes[base + j // 2]
                nibble = (byte >> 4) if j % 2 == 0 else (byte & 0x0F)
                dot += query_vector[j] * ((nibble - 8) / 16.0)
            ranked.append((-dot, index))
        ranked.sort()
        out.append([index for _, index in ranked[:10]])
    return out


def serialize(model):
    dim = model["dim"]
    stride = (dim + 1) // 2
    count = len(model["codes"]) // stride if stride else 0
    return _MAGIC + struct.pack(">HB", count, dim) + model["codes"]


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported index format")
    count, dim = struct.unpack(">HB", data[3:6])
    stride = (dim + 1) // 2
    return {"dim": int(dim), "codes": data[6:6 + count * stride]}
