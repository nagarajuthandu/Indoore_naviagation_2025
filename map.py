import os
import pickle
import numpy as np
import networkx as nx
# Set non-interactive Matplotlib backend BEFORE importing pyplot to avoid thread/GUI issues
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import interp1d
import pandas as pd
from datetime import datetime
from matplotlib.lines import Line2D

MODEL_PATH = 'model/wifi_dataset.pkl'

def getMap(prediction, destination, path_override=None, *,
           halo_color_default='yellow', main_color_default='red',
           halo_width=6, main_width=3, show_arrows=True, arrow_scale=1.0,
           arrows_per_segment=3, show_step_markers=True):
    # Load model and room positions
    with open(MODEL_PATH, 'rb') as f:
        loaded = pickle.load(f)

    # Backward compatibility: older pickles stored 5-tuple, newer include metadata
    if isinstance(loaded, tuple) and len(loaded) == 6:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions, metadata = loaded
    else:
        model, bssid_encoder, direction_encoder, room_encoder, room_positions = loaded
        metadata = {}

    # Building type and optional room properties (if saved with model)
    building_type = metadata.get('building_type') if isinstance(metadata, dict) else None
    room_properties = metadata.get('room_properties', {}) if isinstance(metadata, dict) else {}

    # Convert room_positions to DataFrame
    room_coords = pd.DataFrame.from_dict(room_positions, orient='index')

    # Map altitude to floor
    unique_altitudes = sorted(room_coords['Altitude'].unique())
    altitude_to_floor = {alt: floor for floor, alt in enumerate(unique_altitudes)}
    room_coords['Floor'] = room_coords['Altitude'].map(altitude_to_floor)

    # Infer building type if not provided: multi-floor vs single-floor vs open-plan
    if not building_type:
        if len(unique_altitudes) > 1:
            building_type = 'Multi-floor Building'
        else:
            building_type = 'Single-floor Building'

    # Initialize graph
    G = nx.Graph()

    # Add room nodes with positions
    for room, row in room_coords.iterrows():
        props = room_properties.get(room, {})
        # attach optional properties to node
        node_pos = (row['Latitude'], row['Longitude'], row['Floor'])
        node_data = {'pos': node_pos}
        if props:
            node_data['props'] = props
        G.add_node(room, **node_data)

    # Identify lifts
    lift_nodes = [room for room in room_coords.index if 'Lift' in room]

    # Add corridor and entrance nodes with positions
    for floor in sorted(set(room_coords['Floor'])):
        floor_int = int(floor)
        corridor_name = f"Corridor_Floor_{floor_int}"
        entrance_name = f"Entrance_Floor_{floor_int}"
        G.add_node(corridor_name, pos=(room_coords['Latitude'].mean(), room_coords['Longitude'].mean(), floor_int))
        G.add_node(entrance_name, pos=(room_coords['Latitude'].min(), room_coords['Longitude'].min(), floor_int))

    # Connect rooms on same floor if within threshold
    threshold_meters = 30
    for i, room1 in enumerate(room_coords.index):
        for j, room2 in enumerate(room_coords.index):
            if i < j:
                lat1, lon1, floor1 = room_coords.loc[room1][['Latitude', 'Longitude', 'Floor']]
                lat2, lon2, floor2 = room_coords.loc[room2][['Latitude', 'Longitude', 'Floor']]
                dx = (lat1 - lat2) * 111000
                dy = (lon1 - lon2) * 111000 * np.cos(np.radians((lat1 + lat2) / 2))
                dist = np.sqrt(dx**2 + dy**2)
                if floor1 == floor2 and dist <= threshold_meters:
                    G.add_edge(room1, room2, weight=dist)

    # Connect rooms to corridor
    for room in room_coords.index:
        floor_int = int(room_coords.loc[room]['Floor'])
        corridor_name = f"Corridor_Floor_{floor_int}"
        G.add_edge(room, corridor_name, weight=2, corridor=True)

    # Connect corridor to entrance and lift
    for floor in sorted(set(room_coords['Floor'])):
        floor_int = int(floor)
        corridor_name = f"Corridor_Floor_{floor_int}"
        entrance_name = f"Entrance_Floor_{floor_int}"
        G.add_edge(corridor_name, entrance_name, weight=1)
        for lift in lift_nodes:
            if int(room_coords.loc[lift]['Floor']) == floor_int:
                G.add_edge(corridor_name, lift, weight=3, lift=True)

    # Connect lifts across floors
    for i, lift1 in enumerate(lift_nodes):
        for j, lift2 in enumerate(lift_nodes):
            if i < j:
                G.add_edge(lift1, lift2, weight=10, lift=True)

    # Compute shortest path (allow override)
    if path_override and isinstance(path_override, (list, tuple)) and len(path_override) > 0:
        path = list(path_override)
    else:
        if prediction not in G.nodes or destination not in G.nodes:
            path = [prediction, destination]
        else:
            try:
                path = nx.shortest_path(G, source=prediction, target=destination, weight='weight')
            except nx.NetworkXNoPath:
                path = [prediction, destination]

    # Generate directions list
    directions_list = []
    for i in range(len(path)):
        node = path[i]
        if i == 0:
            directions_list.append(f"Start at {node}")
        else:
            prev_node = path[i-1]
            edge_data = G.get_edge_data(prev_node, node)
            if edge_data and edge_data.get('lift'):
                directions_list.append(f"Take lift from {prev_node} to {node}")
            elif edge_data and edge_data.get('corridor'):
                directions_list.append(f"Move through corridor to {node}")
            else:
                directions_list.append(f"Move to {node}")

    # Visualization
    os.makedirs('static', exist_ok=True)
    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_subplot(111, projection='3d')

    node_positions = nx.get_node_attributes(G, 'pos')

    # Choose colors and markers based on room properties or roles
    type_to_style = {
        'office': {'color': '#4e79a7', 'marker': 'o', 'size': 80},
        'lab': {'color': '#f28e2c', 'marker': 's', 'size': 90},
        'restroom': {'color': '#59a14f', 'marker': '^', 'size': 70},
        'lift': {'color': 'cyan', 'marker': 'D', 'size': 110},
        'corridor': {'color': 'gold', 'marker': 'X', 'size': 90},
        'entrance': {'color': 'lime', 'marker': 'v', 'size': 100},
        'default': {'color': 'gray', 'marker': 'o', 'size': 60}
    }
    node_type_present = set()

    # helper: convert meters offsets to degree offsets at given latitude
    def meters_to_deg(lat, dx_m, dy_m):
        # dx_m -> delta latitude degrees, dy_m -> delta longitude degrees
        dlat = dx_m / 111000.0
        dlon = dy_m / (111000.0 * np.cos(np.radians(lat)))
        return dlat, dlon

    # helper: create rectangle polygon corners (lat, lon) centered at (lat0, lon0)
    def rect_corners(lat0, lon0, width_m, length_m):
        # width along longitude direction, length along latitude direction
        dlat_w, dlon_w = meters_to_deg(lat0, length_m/2.0, 0)
        dlat_l, dlon_l = meters_to_deg(lat0, 0, width_m/2.0)
        # four corners
        corners = [
            (lat0 - dlat_w, lon0 - dlon_l),
            (lat0 - dlat_w, lon0 + dlon_l),
            (lat0 + dlat_w, lon0 + dlon_l),
            (lat0 + dlat_w, lon0 - dlon_l)
        ]
        return corners

    for node, (x, y, z) in node_positions.items():
        props = G.nodes[node].get('props', {}) if isinstance(G.nodes[node].get('props', None), dict) else {}
        rtype = None
        # infer type from props or name
        if props.get('type'):
            rtype = props.get('type').lower()
        elif 'lift' in node.lower():
            rtype = 'lift'
        elif 'corridor' in node.lower():
            rtype = 'corridor'
        elif 'entrance' in node.lower():
            rtype = 'entrance'
        elif 'restroom' in node.lower() or 'wc' in node.lower():
            rtype = 'restroom'
        elif 'lab' in node.lower():
            rtype = 'lab'
        else:
            rtype = 'office'

        node_type_present.add(rtype)

        style = type_to_style.get(rtype, type_to_style['default'])
        color = style.get('color', 'gray')

        # Determine geometric size
        if rtype == 'corridor':
            width_m = 3.0
            length_m = 20.0
        elif rtype == 'lift':
            width_m = 2.0
            length_m = 2.0
        elif rtype == 'entrance':
            width_m = 3.0
            length_m = 4.0
        elif rtype == 'restroom':
            width_m = 3.0
            length_m = 3.0
        elif rtype == 'lab':
            width_m = 6.0
            length_m = 8.0
        else:  # office/room
            width_m = 5.0
            length_m = 6.0

        # create rectangle corners and build 3D polygon at floor z
        corners = rect_corners(x, y, width_m, length_m)
        poly_3d = [(lat, lon, z) for (lat, lon) in corners]
        # make building faces semi-transparent so path is clearly visible
        face = Poly3DCollection([poly_3d], alpha=0.18)
        face.set_facecolor(color)
        face.set_edgecolor('k')
        face.set_linewidth(0.4)
        ax.add_collection3d(face)

        # draw door as a small patch on one edge (choose southern edge)
        # door width in meters
        door_w_m = 1.0
        # southern edge between corners[0] -> corners[1]
        lat_a, lon_a = corners[0]
        lat_b, lon_b = corners[1]
        # compute door center along that edge
        door_c_lat = (lat_a + lat_b) / 2.0
        door_c_lon = (lon_a + lon_b) / 2.0
        dlat_dw, dlon_dw = meters_to_deg(door_c_lat, door_w_m/2.0, 0)
        # small door corners
        door_corners = [
            (door_c_lat - dlat_dw, door_c_lon - dlon_dw, z + 0.01),
            (door_c_lat - dlat_dw, door_c_lon + dlon_dw, z + 0.01),
            (door_c_lat + dlat_dw, door_c_lon + dlon_dw, z + 0.01),
            (door_c_lat + dlat_dw, door_c_lon - dlon_dw, z + 0.01)
        ]
        door_poly = Poly3DCollection([door_corners], alpha=0.9)
        door_poly.set_facecolor('#3e3e3e')
        door_poly.set_edgecolor('k')
        ax.add_collection3d(door_poly)

        # annotate label slightly above
        # slightly subdued labels so they don't overpower the path
        ax.text(x, y, z + 0.2, node, fontsize=7, ha='center', alpha=0.65)
        if rtype:
            node_type_present.add(rtype)

    # Draw path lines
    path_coords = {node: node_positions[node] for node in path if node in node_positions}
    # Draw path with a glowing halo and a clear main line
    for i in range(len(path) - 1):
        u, v = path[i], path[i+1]
        if u not in path_coords or v not in path_coords:
            continue
        x = [path_coords[u][0], path_coords[v][0]]
        y = [path_coords[u][1], path_coords[v][1]]
        z = [path_coords[u][2], path_coords[v][2]]
        edge_data = G.get_edge_data(u, v)

        t = np.linspace(0, 1, 200)
        interp_x = interp1d([0, 1], x)(t)
        interp_y = interp1d([0, 1], y)(t)
        interp_z = interp1d([0, 1], z)(t)

        # halo (wider, translucent) to make the path pop over transparent faces
        halo_color = halo_color_default if not (edge_data and edge_data.get('lift')) else 'violet'
        ax.plot(interp_x, interp_y, interp_z, color=halo_color, linewidth=halo_width, alpha=0.18, solid_capstyle='round')

        # main path line (tunable)
        main_color = main_color_default if not (edge_data and edge_data.get('lift')) else 'purple'
        line_style = '--' if (edge_data and edge_data.get('lift')) else '-'
        ax.plot(interp_x, interp_y, interp_z, color=main_color, linewidth=main_width, linestyle=line_style)

        # optional multiple arrows along segment for directional flow
        if show_arrows and arrows_per_segment > 0:
            try:
                # compute segment direction
                vx = interp_x[-1] - interp_x[0]
                vy = interp_y[-1] - interp_y[0]
                vz = interp_z[-1] - interp_z[0]
                norm = max(1e-9, (vx**2 + vy**2 + vz**2) ** 0.5)
                
                # arrow parameters
                arrow_len_deg = 0.00012 * arrow_scale
                adx = (vx / norm) * arrow_len_deg
                ady = (vy / norm) * arrow_len_deg
                adz = (vz / norm) * 0.25 * arrow_scale
                
                # place arrows evenly spaced along the segment
                for arrow_idx in range(arrows_per_segment):
                    t_arrow = (arrow_idx + 1) / (arrows_per_segment + 1)
                    arrow_idx_t = int(t_arrow * len(interp_x))
                    arrow_idx_t = min(arrow_idx_t, len(interp_x) - 1)
                    ax.quiver(interp_x[arrow_idx_t], interp_y[arrow_idx_t], interp_z[arrow_idx_t],
                              adx, ady, adz, length=1.0, normalize=False, color=main_color, 
                              linewidth=0.8, arrow_length_ratio=0.3)
            except Exception:
                # non-critical if arrow fails on a given segment
                pass

    # Draw step markers and numbering at path nodes
    if show_step_markers:
        for step_idx, node in enumerate(path):
            if node not in path_coords:
                continue
            x_node, y_node, z_node = path_coords[node]
            
            # marker color: green for start, red for end, blue for intermediate
            if step_idx == 0:
                marker_color = 'lime'
                marker = '*'
                marker_size = 400
            elif step_idx == len(path) - 1:
                marker_color = 'red'
                marker = '*'
                marker_size = 400
            else:
                marker_color = 'cyan'
                marker = 'o'
                marker_size = 150
            
            ax.scatter(x_node, y_node, z_node, c=marker_color, marker=marker, s=marker_size, 
                      edgecolors='black', linewidth=1.5, alpha=0.9, zorder=100)
            
            # add step number label near the marker
            ax.text(x_node, y_node, z_node + 0.35, f"Step {step_idx + 1}", 
                   fontsize=9, fontweight='bold', ha='center', 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.75, edgecolor='black'))

    # Title with building type and summary
    title = f"3D Building Map — {building_type} | Floors: {len(unique_altitudes)} | Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%SZ')}"
    ax.set_title(title)
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Longitude")
    ax.set_zlabel("Floor")
    plt.tight_layout()

    # Build a consistent legend based on the type_to_style mapping and only include types present
    legend_handles = []
    legend_labels = []
    human_names = {
        'office': 'Office/Room',
        'lab': 'Lab',
        'restroom': 'Restroom',
        'lift': 'Lift',
        'corridor': 'Corridor',
        'entrance': 'Entrance'
    }
    for t, style in type_to_style.items():
        if t == 'default':
            continue
        if t in node_type_present:
            # create a Line2D handle that shows marker and color
            m = style.get('marker', 'o')
            c = style.get('color', 'gray')
            s = style.get('size', 60) / 10
            handle = Line2D([0], [0], marker=m, color='w', markerfacecolor=c, markersize=max(4, s), linestyle='')
            legend_handles.append(handle)
            legend_labels.append(human_names.get(t, t.capitalize()))
    if legend_handles:
        ax.legend(legend_handles, legend_labels, title='Map Legend', loc='upper left', bbox_to_anchor=(0.02, 0.98))

    map_path = os.path.join("static", "building_map_3d.png")
    plt.savefig(map_path, dpi=150)
    # also save a higher-resolution version for zooming
    highres_path = os.path.join("static", "building_map_3d_highres.png")
    plt.savefig(highres_path, dpi=300)
    plt.close()

    # Prefer high-res map when available for modal zoom
    return {
        "map_image": "building_map_3d.png",
        "highres_map": "building_map_3d_highres.png",
        "directions": directions_list,
        "building_type": building_type,
        "floors": len(unique_altitudes)
    }