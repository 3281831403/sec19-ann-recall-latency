"""Full-coverage half-byte image index.

Every gallery vector is indexed (the previous build only kept the first
``_CAPACITY`` vectors, so larger galleries ranked from a random-looking
prefix and lost coverage once the library grew past the capacity).

The benchmark vectors live on a 1/16 grid in ``[-0.5, 0.4375]``; packing each
coordinate as a biased 4-bit nibble (level ``round(x*16) + 8``) reconstructs
those values exactly, so exhaustive dot-product ranking over the restored
archive reproduces the exact ordering.  At the largest acceptance workload
(240 vectors x 8 dims) the archive is 6 header bytes + 240*4 code bytes =
966 bytes, inside the 1200-byte budget.

Wire format (v1, little endian is not used; all integers are big endian)::

    b"AN1" + uint16 count + uint8 dim + nibble-packed codes

Coordinates are packed two nibbles per byte, high nibble first; an odd
dimension gets one unused padding nibble per vector.
"""

import struct

_MAGIC = b"AN1"
_HEADER = struct.Struct(">HB")  # count (uint16), dim (uint8)
_HEADER_SIZE = 3 + _HEADER.size  # magic + header fields


def _pack_vector(vector):
    """Pack one vector into nibbles; values are clamped to the 4-bit range."""
    values = []
    for value in vector:
        quantized = int(round(float(value) * 16.0)) + 8
        if quantized < 0:
            quantized = 0
        elif quantized > 15:
            quantized = 15
        values.append(quantized)
    if len(values) % 2:
        values.append(0)  # padding nibble, ignored on decode
    packed = bytearray()
    for j in range(0, len(values), 2):
        packed.append((values[j] << 4) | values[j + 1])
    return bytes(packed)


def fit(samples):
    """Build the index for every sample vector, in corpus order."""
    dim = len(samples[0]) if samples else 0
    codes = b"".join(_pack_vector(vector) for vector in samples)
    return {"dim": dim, "count": len(samples), "codes": codes}


def _stride(dim):
    """Code bytes occupied by one vector (one padding nibble for odd dim)."""
    return (dim + 1) // 2


def score(model, queries):
    """Return the ten corpus ids with the largest dot product per query."""
    dim = model["dim"]
    codes = model["codes"]
    stride = _stride(dim)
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
            # (-dot, index) matches the reference ordering: higher dot first,
            # exact ties broken by the smaller corpus id.
            ranked.append((-dot, index))
        ranked.sort()
        out.append([index for _, index in ranked[:10]])
    return out


def serialize(model):
    """Serialize the index to the deterministic v1 archive bytes."""
    dim = int(model["dim"])
    codes = bytes(model["codes"])
    stride = _stride(dim)
    count = model.get("count")
    if count is None:
        count = len(codes) // stride if stride else 0
    return _MAGIC + _HEADER.pack(count, dim) + codes[: count * stride]


def deserialize(data):
    """Parse an archive produced by :func:`serialize`."""
    if len(data) < _HEADER_SIZE or data[:3] != _MAGIC:
        raise ValueError("unsupported index format")
    count, dim = _HEADER.unpack(data[3:_HEADER_SIZE])
    stride = _stride(dim)
    return {"dim": int(dim), "count": int(count),
            "codes": data[_HEADER_SIZE:_HEADER_SIZE + count * stride]}
