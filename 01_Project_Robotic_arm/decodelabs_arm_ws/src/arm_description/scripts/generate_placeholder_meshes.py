#!/usr/bin/env python3
"""Generate stand-in visual STL meshes (pure stdlib, no dependencies).

Each mesh is a capped cylinder centred on the origin, spanning -L/2..+L/2
along Z — exactly the pose of the primitive visuals in arm_core.xacro, so
`use_mesh:=true` works before the real SolidWorks exports are dropped in.
Replace these files with the SolidWorks STLs (same names, metres, binary)
per docs/SOLIDWORKS_GUIDE.md.

Usage:  python3 generate_placeholder_meshes.py [output_dir]
"""
import math
import os
import struct
import sys

LINKS = [
    # name,            radius, length
    ('base_link',      0.090,  0.10),
    ('shoulder_link',  0.070,  0.05),
    ('upper_arm_link', 0.050,  0.40),
    ('forearm_link',   0.045,  0.35),
    ('wrist_1_link',   0.040,  0.08),
    ('wrist_2_link',   0.040,  0.07),
    ('wrist_3_link',   0.035,  0.06),
]

SEGMENTS = 48


def cylinder_triangles(r, l, segments=SEGMENTS):
    """Return list of ((nx,ny,nz), v1, v2, v3) for a capped Z cylinder."""
    tris = []
    hz = l / 2.0
    ring = [(r * math.cos(2 * math.pi * i / segments),
             r * math.sin(2 * math.pi * i / segments)) for i in range(segments)]
    for i in range(segments):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % segments]
        # side (two triangles, outward normals)
        nx, ny = (x0 + x1), (y0 + y1)
        nn = math.hypot(nx, ny) or 1.0
        n = (nx / nn, ny / nn, 0.0)
        tris.append((n, (x0, y0, -hz), (x1, y1, -hz), (x1, y1, hz)))
        tris.append((n, (x0, y0, -hz), (x1, y1, hz), (x0, y0, hz)))
        # top cap (+z)
        tris.append(((0, 0, 1), (0, 0, hz), (x0, y0, hz), (x1, y1, hz)))
        # bottom cap (-z)
        tris.append(((0, 0, -1), (0, 0, -hz), (x1, y1, -hz), (x0, y0, -hz)))
    return tris


def write_binary_stl(path, tris, name):
    header = f'DecodeLabs D6A placeholder mesh: {name}'.encode()[:80]
    header = header.ljust(80, b'\0')
    with open(path, 'wb') as f:
        f.write(header)
        f.write(struct.pack('<I', len(tris)))
        for n, v1, v2, v3 in tris:
            f.write(struct.pack('<3f', *n))
            f.write(struct.pack('<3f', *v1))
            f.write(struct.pack('<3f', *v2))
            f.write(struct.pack('<3f', *v3))
            f.write(struct.pack('<H', 0))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'meshes', 'visual')
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    for name, r, l in LINKS:
        path = os.path.join(out_dir, f'{name}.stl')
        write_binary_stl(path, cylinder_triangles(r, l), name)
        print(f'wrote {path}')


if __name__ == '__main__':
    main()
