import streamlit as st
import os
import shutil
from utils import read_video, save_video, get_center_of_bbox
from trackers import Tracker
import tempfile
import subprocess
import numpy as np
import cv2
import matplotlib.pyplot as plt

st.set_page_config(page_title='Football Analysis System', layout='wide')
st.markdown('<h1 style="text-align:center; color:#1E90FF;">⚽ Football Analysis System</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center; color:#555; font-size:18px;">Upload a football match video, analyze player movement, and visualize statistics and heatmaps interactively!</p>', unsafe_allow_html=True)

field_length = 105  # meters
field_width = 68    # meters
fps = 25  # Default FPS

uploaded_file = st.file_uploader('📹 Upload an input football video', type=['mp4', 'avi'])

if uploaded_file is not None:
    temp_input_dir = tempfile.mkdtemp()
    input_path = os.path.join(temp_input_dir, uploaded_file.name)
    with open(input_path, 'wb') as f:
        f.write(uploaded_file.read())

    tab1, tab2, tab3 = st.tabs(["🎬 Input & Output Video", "📊 Player Heatmaps & Stats", "🧭 Trajectories & Comparison"])

    with tab1:
        st.subheader('Input Video')
        st.video(input_path)

    temp_output_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_output_dir, 'output.avi')
    mp4_output_path = os.path.join(temp_output_dir, 'output.mp4')

    progress_bar = st.progress(0)
    status_text = st.empty()

    def convert_avi_to_mp4(input_avi, output_mp4):
        command = [
            'ffmpeg', '-y', '-i', input_avi,
            '-vcodec', 'libx264', '-acodec', 'aac', output_mp4
        ]
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def compute_player_heatmaps_and_stats(tracks, frame_shape, fps, field_length, field_width):
        player_positions = {}
        for frame_num, player_dict in enumerate(tracks['players']):
            for track_id, player in player_dict.items():
                center = get_center_of_bbox(player['bbox'])
                if track_id not in player_positions:
                    player_positions[track_id] = []
                player_positions[track_id].append(center)
        heatmaps = {}
        stats = {}
        frame_h, frame_w = frame_shape
        meters_per_pixel_x = field_length / frame_w
        meters_per_pixel_y = field_width / frame_h
        for track_id, positions in player_positions.items():
            heatmap = np.zeros((frame_h, frame_w), dtype=np.float32)
            for (x, y) in positions:
                x = int(np.clip(x, 0, frame_w-1))
                y = int(np.clip(y, 0, frame_h-1))
                heatmap[y, x] += 1
            heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=15, sigmaY=15)
            heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
            heatmap = np.uint8(heatmap)
            colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            heatmaps[track_id] = colored_heatmap
            distance_m = 0
            for i in range(1, len(positions)):
                x1, y1 = positions[i-1]
                x2, y2 = positions[i]
                dx = (x2 - x1) * meters_per_pixel_x
                dy = (y2 - y1) * meters_per_pixel_y
                distance_m += np.sqrt(dx**2 + dy**2)
            total_time = len(positions) / fps if fps else 1
            avg_speed_mps = distance_m / total_time if total_time > 0 else 0
            avg_speed_kmh = avg_speed_mps * 3.6
            stats[track_id] = {
                'distance_m': distance_m,
                'avg_speed_mps': avg_speed_mps,
                'avg_speed_kmh': avg_speed_kmh,
                'frames': len(positions),
                'positions': positions  # Store for trajectory
            }
        return heatmaps, stats

    @st.cache_data(show_spinner=False)
    def process_video_cached(input_path, output_path, mp4_output_path):
        video_frames = read_video(input_path)
        tracker = Tracker("models/best.pt")
        tracks = tracker.get_object_tracks(video_frames, read_from_stub=False, stub_path='tracker_stubs/player_detection.pkl')
        output_video_frames = tracker.draw_annotations(video_frames, tracks)
        save_video(output_video_frames, output_path)
        convert_avi_to_mp4(output_path, mp4_output_path)
        frame_shape = output_video_frames[0].shape[:2]
        heatmaps, stats = compute_player_heatmaps_and_stats(tracks, frame_shape, fps, field_length, field_width)
        return heatmaps, stats

    def process_video(input_path, output_path, mp4_output_path):
        total_steps = 4
        progress_bar.progress(1/total_steps)
        status_text.info('Tracking objects...')
        # Only the first call to process_video_cached will compute, subsequent calls will use cache
        heatmaps, stats = process_video_cached(input_path, output_path, mp4_output_path)
        progress_bar.progress(2/total_steps)
        status_text.info('🎨 Drawing annotations...')
        progress_bar.progress(3/total_steps)
        status_text.info('💾 Saving AVI...')
        status_text.info('🔄 Converting to MP4...')
        progress_bar.progress(1.0)
        status_text.success('✅ Done!')
        return heatmaps, stats

    run_analysis = st.button('🚀 Run Analysis', use_container_width=True)
    if run_analysis or ('heatmaps' in st.session_state and 'stats' in st.session_state and 'mp4_output_path' in st.session_state):
        if run_analysis or 'heatmaps' not in st.session_state or 'stats' not in st.session_state or 'mp4_output_path' not in st.session_state:
            heatmaps, stats = process_video(input_path, output_path, mp4_output_path)
            st.session_state['heatmaps'] = heatmaps
            st.session_state['stats'] = stats
            st.session_state['mp4_output_path'] = mp4_output_path
        else:
            heatmaps = st.session_state['heatmaps']
            stats = st.session_state['stats']
            mp4_output_path = st.session_state['mp4_output_path']

        with tab1:
            st.subheader('Output Video')
            st.video(mp4_output_path)
            st.success('Analysis complete! Switch to the next tab to view player heatmaps and statistics.')
        with tab2:
            st.header('📊 Player Heatmaps and Statistics')
            player_ids = sorted(heatmaps.keys())
            # Player selection for comparison
            st.markdown('**Select two players to compare:**')
            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                player1 = st.selectbox('Player 1', player_ids, key='player1')
            with col_sel2:
                player2 = st.selectbox('Player 2', player_ids, index=1 if len(player_ids)>1 else 0, key='player2')
            comp_cols = st.columns(2)
            for idx, pid in enumerate([player1, player2]):
                with comp_cols[idx]:
                    st.markdown(f'<h4 style="color:#1E90FF;">Player ID: {pid}</h4>', unsafe_allow_html=True)
                    st.image(heatmaps[pid], caption=f'Heatmap for Player {pid}', channels='BGR', use_container_width=True)
                    st.metric(label='Distance Covered (meters)', value=f"{stats[pid]['distance_m']:.2f}")
                    st.metric(label='Average Speed (m/s)', value=f"{stats[pid]['avg_speed_mps']:.2f}")
                    st.metric(label='Average Speed (km/h)', value=f"{stats[pid]['avg_speed_kmh']:.2f}")
                    st.metric(label='Frames Tracked', value=f"{stats[pid]['frames']}")
            st.markdown('---')
            st.header('All Players')
            for track_id in player_ids:
                st.markdown(f'<h4 style="color:#1E90FF;">Player ID: {track_id}</h4>', unsafe_allow_html=True)
                col1, col2 = st.columns([1,1])
                with col1:
                    st.image(heatmaps[track_id], caption=f'Heatmap for Player {track_id}', channels='BGR', use_container_width=True)
                with col2:
                    st.metric(label='Distance Covered (meters)', value=f"{stats[track_id]['distance_m']:.2f}")
                    st.metric(label='Average Speed (m/s)', value=f"{stats[track_id]['avg_speed_mps']:.2f}")
                    st.metric(label='Average Speed (km/h)', value=f"{stats[track_id]['avg_speed_kmh']:.2f}")
                    st.metric(label='Frames Tracked', value=f"{stats[track_id]['frames']}")
                st.markdown('---')
        with tab3:
            st.header('🧭 Animated Trajectories')
            st.markdown('Select a player to view their movement trajectory:')
            player_ids = sorted(stats.keys())
            selected_pid = st.selectbox('Player for Trajectory', player_ids, key='traj_player')
            positions = stats[selected_pid]['positions']
            # Plot trajectory on a field
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.set_xlim(0, field_length)
            ax.set_ylim(0, field_width)
            ax.set_xlabel('Field Length (meters)')
            ax.set_ylabel('Field Width (meters)')
            ax.set_title(f'Trajectory for Player {selected_pid}')
            # Convert pixel positions to meters
            frame_h, frame_w = frame_shape = heatmaps[selected_pid].shape[:2]
            meters_per_pixel_x = field_length / frame_w
            meters_per_pixel_y = field_width / frame_h
            xs = [x * meters_per_pixel_x for x, y in positions]
            ys = [y * meters_per_pixel_y for x, y in positions]
            ax.plot(xs, ys, marker='o', color='#1E90FF', linewidth=2, markersize=4)
            ax.invert_yaxis()
            st.pyplot(fig)

    # Clean up temp files on rerun/exit
    # shutil.rmtree(temp_input_dir)
    # shutil.rmtree(temp_output_dir)
