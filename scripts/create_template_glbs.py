"""Generate basic geometric template GLB files for certification testing."""
import numpy as np
import trimesh
from pathlib import Path

def create_rectangle_frame():
    """Create a basic metal rectangle frame with all required components."""
    # Dimensions in meters
    lens_width = 0.052
    lens_height = 0.040
    bridge_width = 0.016
    frame_width = lens_width * 2 + bridge_width
    temple_length = 0.145
    rim_thickness = 0.0012
    
    meshes = {}
    
    # Left and Right Lenses (rectangular)
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        vertices = np.array([
            [x_offset - lens_width/2, lens_height/2, 0],
            [x_offset + lens_width/2, lens_height/2, 0],
            [x_offset + lens_width/2, -lens_height/2, 0],
            [x_offset - lens_width/2, -lens_height/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        meshes[f"{side}Lens"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Left and Right Rims (thin rectangles around lenses)
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        # Create a thin rectangular rim
        outer = lens_width / 2 + rim_thickness
        inner = lens_width / 2
        h_outer = lens_height / 2 + rim_thickness
        h_inner = lens_height / 2
        
        vertices = []
        # Outer quad
        vertices.extend([
            [x_offset - outer, h_outer, 0],
            [x_offset + outer, h_outer, 0],
            [x_offset + outer, -h_outer, 0],
            [x_offset - outer, -h_outer, 0],
        ])
        # Inner quad
        vertices.extend([
            [x_offset - inner, h_inner, 0],
            [x_offset + inner, h_inner, 0],
            [x_offset + inner, -h_inner, 0],
            [x_offset - inner, -h_inner, 0],
        ])
        vertices = np.array(vertices)
        
        # Connect outer to inner as a rim
        faces = []
        for i in range(4):
            next_i = (i + 1) % 4
            # Top face between outer and inner
            faces.append([i, next_i, i + 4])
            faces.append([next_i, next_i + 4, i + 4])
        
        meshes[f"{side}Rim"] = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))
    
    # Bridge (straight connector)
    bridge_height = 0.004
    bridge_depth = 0.002
    vertices = np.array([
        [-bridge_width/2, bridge_height/2, bridge_depth/2],
        [bridge_width/2, bridge_height/2, bridge_depth/2],
        [bridge_width/2, -bridge_height/2, bridge_depth/2],
        [-bridge_width/2, -bridge_height/2, bridge_depth/2],
        [-bridge_width/2, bridge_height/2, -bridge_depth/2],
        [bridge_width/2, bridge_height/2, -bridge_depth/2],
        [bridge_width/2, -bridge_height/2, -bridge_depth/2],
        [-bridge_width/2, -bridge_height/2, -bridge_depth/2],
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # front
        [4, 7, 6], [4, 6, 5],  # back
        [0, 4, 5], [0, 5, 1],  # top
        [3, 2, 6], [3, 6, 7],  # bottom
        [0, 3, 7], [0, 7, 4],  # left
        [1, 5, 6], [1, 6, 2],  # right
    ])
    meshes["Bridge"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Frame (combined front)
    meshes["Frame"] = trimesh.util.concatenate([meshes["LeftRim"], meshes["RightRim"], meshes["Bridge"]])
    
    # Temples (simple straight arms)
    for side, x_start in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        temple_width = 0.004
        temple_height = 0.006
        vertices = np.array([
            [x_start, temple_height/2, 0],
            [x_start - np.sign(x_start) * temple_length, temple_height/2, -0.03],
            [x_start - np.sign(x_start) * temple_length, -temple_height/2, -0.03],
            [x_start, -temple_height/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        meshes[f"{side}Temple"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Hinges (small cubes at temple attachment points)
    for side, x_pos in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        hinge_size = 0.003
        vertices = np.array([
            [x_pos - hinge_size/2, hinge_size/2, hinge_size/2],
            [x_pos + hinge_size/2, hinge_size/2, hinge_size/2],
            [x_pos + hinge_size/2, -hinge_size/2, hinge_size/2],
            [x_pos - hinge_size/2, -hinge_size/2, hinge_size/2],
            [x_pos - hinge_size/2, hinge_size/2, -hinge_size/2],
            [x_pos + hinge_size/2, hinge_size/2, -hinge_size/2],
            [x_pos + hinge_size/2, -hinge_size/2, -hinge_size/2],
            [x_pos - hinge_size/2, -hinge_size/2, -hinge_size/2],
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5],
            [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
        ])
        meshes[f"{side}Hinge"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    return meshes


def create_aviator_frame():
    """Create a basic metal aviator frame."""
    lens_width = 0.055
    lens_height = 0.050
    bridge_width = 0.014
    frame_width = lens_width * 2 + bridge_width
    temple_length = 0.140
    
    meshes = {}
    
    # Teardrop-shaped lenses for aviators
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        # Create approximate teardrop using circle plus bottom point
        angles = np.linspace(0, np.pi * 2, 20)
        vertices = []
        for angle in angles:
            x = x_offset + lens_width / 2 * np.cos(angle) * 0.9
            y = lens_height / 2 * np.sin(angle)
            if y < 0:  # Bottom half, make it pointer
                y *= 1.2
            vertices.append([x, y, 0])
        
        vertices = np.array(vertices)
        # Simple fan triangulation
        center = np.array([[x_offset, 0, 0]])
        faces = []
        for i in range(len(vertices)):
            faces.append([len(center) - 1, i, (i + 1) % len(vertices)])
        
        all_verts = np.vstack([center, vertices])
        meshes[f"{side}Lens"] = trimesh.Trimesh(vertices=all_verts, faces=np.array(faces))
    
    # Similar structure to rectangle, adapted for aviator
    # Rims
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        # Simplified rim - just offset the lens shape slightly
        angles = np.linspace(0, np.pi * 2, 20)
        rim_width = 0.0015
        
        outer_verts = []
        inner_verts = []
        for angle in angles:
            x = lens_width / 2 * np.cos(angle) * 0.9
            y = lens_height / 2 * np.sin(angle)
            if y < 0:
                y *= 1.2
            
            outer_verts.append([x_offset + x * 1.05, y * 1.05, 0])
            inner_verts.append([x_offset + x, y, 0])
        
        vertices = np.vstack([np.array(outer_verts), np.array(inner_verts)])
        faces = []
        n = len(outer_verts)
        for i in range(n):
            next_i = (i + 1) % n
            faces.append([i, next_i, i + n])
            faces.append([next_i, next_i + n, i + n])
        
        meshes[f"{side}Rim"] = trimesh.Trimesh(vertices=vertices, faces=np.array(faces))
    
    # Bridge (curved top bar typical of aviators)
    bridge_vertices = []
    for t in np.linspace(-1, 1, 10):
        x = t * bridge_width / 2
        y = 0.003 * (1 - t**2)  # Slight upward curve
        bridge_vertices.append([x, y, 0.001])
        bridge_vertices.append([x, y, -0.001])
    
    bridge_vertices = np.array(bridge_vertices)
    faces = []
    for i in range(0, len(bridge_vertices) - 2, 2):
        faces.extend([[i, i+2, i+1], [i+1, i+2, i+3]])
    
    meshes["Bridge"] = trimesh.Trimesh(vertices=bridge_vertices, faces=np.array(faces))
    meshes["Frame"] = trimesh.util.concatenate([meshes["LeftRim"], meshes["RightRim"], meshes["Bridge"]])
    
    # Temples and hinges (similar to rectangle)
    for side, x_start in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        temple_width = 0.004
        temple_height = 0.005
        vertices = np.array([
            [x_start, temple_height/2, 0],
            [x_start - np.sign(x_start) * temple_length, temple_height/2, -0.035],
            [x_start - np.sign(x_start) * temple_length, -temple_height/2, -0.035],
            [x_start, -temple_height/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        meshes[f"{side}Temple"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    for side, x_pos in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        hinge_size = 0.003
        center = np.array([x_pos, 0, 0])
        hinge = trimesh.creation.box(extents=[hinge_size, hinge_size, hinge_size])
        hinge.vertices += center
        meshes[f"{side}Hinge"] = hinge
    
    return meshes


def create_browline_metal_frame():
    """Create a browline frame with metal bottom rim and brow."""
    lens_width = 0.050
    lens_height = 0.038
    bridge_width = 0.015
    frame_width = lens_width * 2 + bridge_width
    temple_length = 0.142
    
    meshes = {}
    
    # Lenses
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        vertices = np.array([
            [x_offset - lens_width/2, lens_height/2, 0],
            [x_offset + lens_width/2, lens_height/2, 0],
            [x_offset + lens_width/2, -lens_height/2, 0],
            [x_offset - lens_width/2, -lens_height/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        meshes[f"{side}Lens"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Rims (only bottom and sides - browline style)
    for side, x_offset in [("Left", -lens_width/2 - bridge_width/2), ("Right", lens_width/2 + bridge_width/2)]:
        rim_thickness = 0.0012
        # Create bottom rim only (characteristic of browline)
        vertices = np.array([
            [x_offset - lens_width/2 - rim_thickness, -lens_height/2, 0.001],
            [x_offset + lens_width/2 + rim_thickness, -lens_height/2, 0.001],
            [x_offset + lens_width/2 + rim_thickness, -lens_height/2 - rim_thickness*3, 0.001],
            [x_offset - lens_width/2 - rim_thickness, -lens_height/2 - rim_thickness*3, 0.001],
            [x_offset - lens_width/2 - rim_thickness, -lens_height/2, -0.001],
            [x_offset + lens_width/2 + rim_thickness, -lens_height/2, -0.001],
            [x_offset + lens_width/2 + rim_thickness, -lens_height/2 - rim_thickness*3, -0.001],
            [x_offset - lens_width/2 - rim_thickness, -lens_height/2 - rim_thickness*3, -0.001],
        ])
        faces = np.array([
            [0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5],
            [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
            [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
        ])
        meshes[f"{side}Rim"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    # Bridge
    bridge_height = 0.004
    bridge_depth = 0.002
    vertices = np.array([
        [-bridge_width/2, bridge_height/2, bridge_depth/2],
        [bridge_width/2, bridge_height/2, bridge_depth/2],
        [bridge_width/2, -bridge_height/2, bridge_depth/2],
        [-bridge_width/2, -bridge_height/2, bridge_depth/2],
        [-bridge_width/2, bridge_height/2, -bridge_depth/2],
        [bridge_width/2, bridge_height/2, -bridge_depth/2],
        [bridge_width/2, -bridge_height/2, -bridge_depth/2],
        [-bridge_width/2, -bridge_height/2, -bridge_depth/2],
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5],
        [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
        [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2],
    ])
    meshes["Bridge"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    meshes["Frame"] = trimesh.util.concatenate([meshes["LeftRim"], meshes["RightRim"], meshes["Bridge"]])
    
    # Temples and hinges
    for side, x_start in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        temple_width = 0.004
        temple_height = 0.005
        vertices = np.array([
            [x_start, temple_height/2, 0],
            [x_start - np.sign(x_start) * temple_length, temple_height/2, -0.032],
            [x_start - np.sign(x_start) * temple_length, -temple_height/2, -0.032],
            [x_start, -temple_height/2, 0],
        ])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        meshes[f"{side}Temple"] = trimesh.Trimesh(vertices=vertices, faces=faces)
    
    for side, x_pos in [("Left", -frame_width/2), ("Right", frame_width/2)]:
        hinge_size = 0.003
        center = np.array([x_pos, 0, 0])
        hinge = trimesh.creation.box(extents=[hinge_size, hinge_size, hinge_size])
        hinge.vertices += center
        meshes[f"{side}Hinge"] = hinge
    
    return meshes


def save_template_scene(meshes, output_path):
    """Save meshes as a GLB scene."""
    scene = trimesh.Scene()
    for name, mesh in meshes.items():
        # Add simple material
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=[128, 128, 128, 255])
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    
    scene.export(output_path, file_type="glb")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    base_path = Path(__file__).parent.parent / "templates" / "production"
    
    # Create metal rectangle template
    rect_meshes = create_rectangle_frame()
    save_template_scene(rect_meshes, base_path / "metal_rectangle_01" / "template.glb")
    
    # Create metal aviator template
    aviator_meshes = create_aviator_frame()
    save_template_scene(aviator_meshes, base_path / "metal_aviator_01" / "template.glb")
    
    # Create browline metal template
    browline_meshes = create_browline_metal_frame()
    save_template_scene(browline_meshes, base_path / "browline_metal_01" / "template.glb")
