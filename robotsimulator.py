import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import time

st.set_page_config(page_title="Robotics Expert System", layout="wide")

# -------------------------------------------------
# Session State Initialization
# -------------------------------------------------
if "dh_params" not in st.session_state:
    st.session_state.dh_params = None
if "fk_result" not in st.session_state:
    st.session_state.fk_result = None
if "ik_result" not in st.session_state:
    st.session_state.ik_result = None
if "fd_result" not in st.session_state:
    st.session_state.fd_result = None
if "id_result" not in st.session_state:
    st.session_state.id_result = None
if "is_playing" not in st.session_state:
    st.session_state.is_playing = False

# ---------------- Navigation ----------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Module",
    ["Robot Simulator", "Forward Kinematics", "Inverse Kinematics", "Forward Dynamics", "Inverse Dynamics"]
)

# ---------------- DH Functions ----------------
def dh_transform(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta)*np.cos(alpha),  np.sin(theta)*np.sin(alpha), a*np.cos(theta)],
        [np.sin(theta),  np.cos(theta)*np.cos(alpha), -np.cos(theta)*np.sin(alpha), a*np.sin(theta)],
        [0,              np.sin(alpha),               np.cos(alpha),               d],
        [0,              0,                           0,                           1],
    ])

def forward_kinematics(dh_params):
    T = np.eye(4)
    positions = [(0, 0, 0)]
    matrices = []
    for p in dh_params:
        T = T @ dh_transform(*p)
        matrices.append(T.copy())
        positions.append((T[0, 3], T[1, 3], T[2, 3]))
    return positions, T, matrices

def plot_robot_3d(positions, matrices):
    fig = go.Figure()
    x, y, z = zip(*positions)
    
    # Plot links and joints
    fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines+markers", 
                               marker=dict(size=6, color='black'),
                               line=dict(width=8, color='orange'), name="Robot Structure"))

    # Plot coordinate frames for each joint
    for T in matrices:
        origin = T[:3, 3]
        scale = 0.5
        for axis, color, name in zip([T[:3,0], T[:3,1], T[:3,2]], ["red","green","blue"], ["X","Y","Z"]):
            end = origin + axis * scale
            fig.add_trace(go.Scatter3d(
                x=[origin[0], end[0]], y=[origin[1], end[1]], z=[origin[2], end[2]],
                mode="lines", line=dict(color=color, width=4), showlegend=False
            ))
            
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-5, 5]),
            yaxis=dict(range=[-5, 5]),
            zaxis=dict(range=[0, 10]),
            xaxis_title="X", yaxis_title="Y", zaxis_title="Z"
        ), 
        height=600,
        margin=dict(l=0, r=0, b=0, t=0)
    )
    return fig

# =========================================================
# ROBOT SIMULATOR
# =========================================================
if page == "Robot Simulator":
    st.title("🤖 Robot Simulator")

    # Action Buttons Row
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("▶️ Play Animation"):
            st.session_state.is_playing = not st.session_state.is_playing

    with col2:
        if st.button("🗑️ Delete Current Config"):
            st.session_state.dh_params = None
            st.session_state.fk_result = None
            st.rerun()

    with col3:
        if st.button("🔄 Reset All Data"):
            for key in list(st.session_state.keys()):
                st.session_state[key] = None
            st.session_state.is_playing = False
            st.rerun()

    if st.session_state.dh_params is None:
        st.info("No robot configuration available. Go to **Forward Kinematics** to define a robot.")
    else:
        placeholder = st.empty()
        
        # Simple animation logic if "Play" is active
        if st.session_state.is_playing:
            for t in np.linspace(0, 10, 20):  # Simulate 20 frames
                temp_params = []
                for i, p in enumerate(st.session_state.dh_params):
                    # Oscillate theta (index 3) based on time
                    new_p = list(p)
                    new_p[3] += np.sin(t + i) 
                    temp_params.append(new_p)
                
                pos, _, mats = forward_kinematics(temp_params)
                placeholder.plotly_chart(plot_robot_3d(pos, mats), use_container_width=True)
                time.sleep(0.1)
        else:
            positions, _, matrices = forward_kinematics(st.session_state.dh_params)
            placeholder.plotly_chart(plot_robot_3d(positions, matrices), use_container_width=True)

    # Display individual module results
    with st.expander("View Calculation Results"):
        res_col1, res_col2 = st.columns(2)
        if st.session_state.fk_result is not None:
            res_col1.write("**FK Matrix:**")
            res_col1.dataframe(st.session_state.fk_result)
        if st.session_state.ik_result is not None:
            res_col2.write("**IK Solution:**")
            res_col2.json(st.session_state.ik_result)

# =========================================================
# FORWARD KINEMATICS
# =========================================================
elif page == "Forward Kinematics":
    st.title("⚙️ Forward Kinematics (DH Configuration)")
    

    dof = st.sidebar.slider("Number of Joints", 1, 6, 3)
    dh_params = []

    cols = st.columns(dof)
    for i in range(dof):
        with cols[i]:
            st.markdown(f"**Joint {i+1}**")
            j_type = st.selectbox("Type", ["Revolute", "Prismatic"], key=f"type_{i}")
            a = st.number_input(f"a (length)", 0.0, 5.0, 1.0, key=f"a_{i}")
            alpha = np.deg2rad(st.number_input(f"α (twist °)", -180, 180, 0, key=f"al_{i}"))

            if j_type == "Revolute":
                d = st.number_input(f"d (offset)", 0.0, 5.0, 0.0, key=f"d_{i}")
                theta = np.deg2rad(st.slider(f"θ (angle °)", -180, 180, 0, key=f"t_{i}"))
            else:
                d = st.slider(f"d (extension)", 0.0, 5.0, 1.0, key=f"p_{i}")
                theta = np.deg2rad(st.number_input(f"θ (angle °)", -180, 180, 0, key=f"t_fixed_{i}"))
            
            dh_params.append([a, alpha, d, theta])

    if st.button("Update Simulator Model"):
        _, T, _ = forward_kinematics(dh_params)
        st.session_state.dh_params = dh_params
        st.session_state.fk_result = T
        st.success("Robot model updated! Go to the Simulator page.")
        st.dataframe(pd.DataFrame(T, columns=['X','Y','Z','W']))

# =========================================================
# INVERSE KINEMATICS (2-LINK)
# =========================================================
elif page == "Inverse Kinematics":
    st.title("🎯 Inverse Kinematics (2-Link Planar)")
    
    c1, c2 = st.columns(2)
    L1 = c1.number_input("Link 1 Length", 0.1, 10.0, 2.0)
    L2 = c1.number_input("Link 2 Length", 0.1, 10.0, 1.5)
    target_x = c2.number_input("Target X", -5.0, 5.0, 2.0)
    target_y = c2.number_input("Target Y", -5.0, 5.0, 1.0)

    # IK Calculation
    dist_sq = target_x**2 + target_y**2
    D = (dist_sq - L1**2 - L2**2) / (2 * L1 * L2)

    if -1 <= D <= 1:
        theta2 = np.arccos(D)
        theta1 = np.arctan2(target_y, target_x) - np.arctan2(L2*np.sin(theta2), L1+L2*np.cos(theta2))
        
        st.session_state.ik_result = {
            "theta1_deg": float(np.rad2deg(theta1)),
            "theta2_deg": float(np.rad2deg(theta2)),
            "target": [target_x, target_y]
        }
        st.success(f"Solution Found: θ1={np.rad2deg(theta1):.2f}°, θ2={np.rad2deg(theta2):.2f}°")
    else:
        st.error("Target is out of reach (Workspace Violation)")

# =========================================================
# DYNAMICS (FORWARD/INVERSE)
# =========================================================
elif page in ["Forward Dynamics", "Inverse Dynamics"]:
    st.title(f"⚖️ {page}")
    m = st.number_input("Mass (kg)", 0.1, 100.0, 1.0)
    
    if page == "Forward Dynamics":
        force = st.number_input("Applied Force/Torque (N/Nm)", -100.0, 100.0, 10.0)
        acc = force / m
        st.metric("Resulting Acceleration", f"{acc:.2f} m/s²")
        st.session_state.fd_result = {"mass": m, "force": force, "accel": acc}
    else:
        acc = st.number_input("Desired Acceleration (m/s²)", -50.0, 50.0, 5.0)
        force = m * acc
        st.metric("Required Force/Torque", f"{force:.2f} N/Nm")
        st.session_state.id_result = {"mass": m, "accel": acc, "force": force}
