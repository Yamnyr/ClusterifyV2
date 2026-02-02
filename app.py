import streamlit as st
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import requests
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict, Optional

# ============================================================================
# CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Clusterify 🎵",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
load_css("styles.css")

SPOTIFY_CLIENT_ID = st.secrets["spotify"]["client_id"]
SPOTIFY_CLIENT_SECRET = st.secrets["spotify"]["client_secret"]
SPOTIFY_REDIRECT_URI = st.secrets["spotify"]["redirect_uri"]
SPOTIFY_SCOPE = st.secrets["spotify"]["scope"]

RECCOBEATS_BASE_URL = st.secrets["reccobeats"]["base_url"]
RECCOBEATS_CHUNK_SIZE = st.secrets["reccobeats"]["chunk_size"]

# ============================================================================
# INITIALISATION SESSION STATE (inchangée)
# ============================================================================
if 'sp' not in st.session_state:
    st.session_state.sp = None
if 'playlists' not in st.session_state:
    st.session_state.playlists = []
if 'selected_playlist' not in st.session_state:
    st.session_state.selected_playlist = None
if 'clustering_results' not in st.session_state:
    st.session_state.clustering_results = None
if 'audio_features' not in st.session_state:
    st.session_state.audio_features = []


# ============================================================================
# FONCTIONS UTILITAIRES (inchangées)
# ============================================================================
def chunk_list(lst: List, size: int) -> List[List]:
    """Divise une liste en chunks de taille donnée"""
    return [lst[i:i + size] for i in range(0, len(lst), size)]


def sleep_between_requests(seconds: float = 0.1):
    """Pause entre les requêtes API pour respecter les rate limits"""
    time.sleep(seconds)


# ============================================================================
# AUTHENTIFICATION SPOTIFY (inchangée, sauf le cache_resource)
# ============================================================================
@st.cache_resource
def get_spotify_client():
    """Initialise et retourne le client Spotify avec OAuth"""
    try:
        sp_oauth = SpotifyOAuth(
            client_id=SPOTIFY_CLIENT_ID,
            client_secret=SPOTIFY_CLIENT_SECRET,
            redirect_uri=SPOTIFY_REDIRECT_URI,
            scope=SPOTIFY_SCOPE,
            cache_path=".spotify_cache",
            open_browser=True
        )
        token_info = sp_oauth.get_cached_token()
        if not token_info:
            token_info = sp_oauth.get_access_token(as_dict=True)
        if token_info:
            return spotipy.Spotify(auth=token_info['access_token'])
        return None
    except Exception as e:
        st.error(f"❌ Erreur d'authentification Spotify: {e}")
        return None

# ============================================================================
# RÉCUPÉRATION DES DONNÉES SPOTIFY (inchangée)
# ============================================================================
def fetch_user_playlists(sp: spotipy.Spotify) -> List[Dict]:
    """Récupère toutes les playlists de l'utilisateur"""
    try:
        playlists = []
        offset = 0
        limit = 50
        while True:
            results = sp.current_user_playlists(limit=limit, offset=offset)
            user_id = sp.current_user()['id']
            playlists.extend(results['items'])
            if not results['next']:
                break
            offset += limit
            sleep_between_requests(0.05)
        return playlists
    except Exception as e:
        st.error(f"❌ Erreur lors de la récupération des playlists: {e}")
        return []


def fetch_playlist_tracks(sp: spotipy.Spotify, playlist_id: str) -> List[Dict]:
    """Récupère tous les morceaux d'une playlist"""
    try:
        all_tracks = []
        offset = 0
        limit = 100

        with st.spinner(f"📥 Récupération des morceaux..."):

            progress_bar = st.progress(0, text="Progression: 0 morceaux")
            total_estimated = 1

            while True:
                results = sp.playlist_tracks(
                    playlist_id,
                    limit=limit,
                    offset=offset,
                    fields='items.track(id,name,artists),next,total'
                )

                tracks = [
                    item['track']
                    for item in results['items']
                    if item['track'] and item['track']['id']
                ]
                all_tracks.extend(tracks)

                total = results['total']
                if offset == 0:
                    total_estimated = total

                progress = min(len(all_tracks) / total_estimated, 1.0)
                progress_bar.progress(progress, text=f"Progression: {len(all_tracks)}/{total} morceaux")

                if not results['next']:
                    break
                offset += limit
                sleep_between_requests(0.05)

            progress_bar.empty()

        return all_tracks
    except Exception as e:
        st.error(f"❌ Erreur lors de la récupération des morceaux: {e}")
        return []


# Fonctions Reccobeats (inchangées)
def fetch_reccobeats_track_ids(spotify_ids: List[str]) -> List[Dict]:
    recco_tracks = []
    chunks = chunk_list(spotify_ids, RECCOBEATS_CHUNK_SIZE)
    with st.spinner(f"🔄 Conversion des IDs Spotify → Reccobeats..."):
        progress_bar = st.progress(0)
        for idx, chunk in enumerate(chunks):
            try:
                url = f"{RECCOBEATS_BASE_URL}/track?ids={','.join(chunk)}"
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('content'):
                        recco_tracks.extend(data['content'])
                else:
                    st.warning(f"⚠️ Erreur API Reccobeats Track (chunk {idx + 1}): Status {response.status_code}")
                progress_bar.progress((idx + 1) / len(chunks))
                sleep_between_requests()
            except Exception as e:
                st.warning(f"⚠️ Erreur lors de la récupération du chunk {idx + 1}: {e}")
        progress_bar.empty()
    return recco_tracks


def fetch_reccobeats_audio_features(reccobeats_ids: List[str]) -> List[Dict]:
    audio_features = []
    chunks = chunk_list(reccobeats_ids, RECCOBEATS_CHUNK_SIZE)
    with st.spinner(f"🎼 Récupération des caractéristiques audio..."):
        progress_bar = st.progress(0)
        for idx, chunk in enumerate(chunks):
            try:
                url = f"{RECCOBEATS_BASE_URL}/audio-features?ids={','.join(chunk)}"
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    if data.get('content'):
                        audio_features.extend(data['content'])
                else:
                    st.warning(f"⚠️ Erreur API Reccobeats Features (chunk {idx + 1}): Status {response.status_code}")
                progress_bar.progress((idx + 1) / len(chunks))
                sleep_between_requests()
            except Exception as e:
                st.warning(f"⚠️ Erreur lors de la récupération du chunk {idx + 1}: {e}")
        progress_bar.empty()
    return audio_features


# Fonctions de Clustering (inchangées)
def prepare_features_matrix(audio_features: List[Dict]) -> np.ndarray:
    """Prépare la matrice de features pour le clustering"""
    feature_matrix = []
    for f in audio_features:
        features = [
            f['acousticness'] * 1.0,
            f['danceability'] * 2.0,
            f['energy'] * 2.0,
            f['valence'] * 1.5,
            f['tempo'] / 160.0,
            (f['loudness'] + 60) / 60.0,
            f['instrumentalness'] * 2.0,
            f['liveness'] * 1.0,
            f['speechiness'] * 2.0,
            f.get('key', 0) / 11.0,
            f.get('mode', 0) * 0.5
        ]
        feature_matrix.append(features)
    return np.array(feature_matrix)


def find_optimal_k(data: np.ndarray, max_k: int = 25) -> tuple:
    """Détermine le nombre optimal de clusters avec la méthode du coude améliorée"""
    n_samples = len(data)
    if n_samples < 50:
        max_k = min(5, n_samples // 2)
    elif n_samples < 100:
        max_k = 8
    elif n_samples < 300:
        max_k = 12
    elif n_samples < 600:
        max_k = 18
    else:
        max_k = min(25, max(15, n_samples // 40))
    if max_k < 2:
        return (1, [])
    elbow_data = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=100, random_state=42, n_init=10)
        kmeans.fit(data)
        sse = kmeans.inertia_
        elbow_data.append({'k': k, 'sse': sse})
    if len(elbow_data) >= 4:
        sse_ratios = []
        for i in range(1, len(elbow_data)):
            ratio = elbow_data[i]['sse'] / elbow_data[i - 1]['sse']
            sse_ratios.append({'k': i + 1, 'ratio': ratio})
        optimal_k = 3
        for i in range(2, len(sse_ratios) - 1):
            slope_change = abs(sse_ratios[i]['ratio'] - sse_ratios[i - 1]['ratio'])
            if slope_change > 0.02 and sse_ratios[i]['k'] >= 5:
                optimal_k = sse_ratios[i]['k']
        min_k_by_size = max(5, int(np.sqrt(n_samples) / 3))
        optimal_k = max(optimal_k, min(min_k_by_size, max_k))
        return (optimal_k, elbow_data)
    default_k = max(5, min(int(np.sqrt(n_samples / 2)), max_k))
    return (default_k, elbow_data)


def perform_clustering(audio_features: List[Dict], k: Optional[int] = None) -> Dict:
    """Effectue le clustering K-means avec PCA"""
    raw_matrix = prepare_features_matrix(audio_features)
    scaler = StandardScaler()
    standardized_data = scaler.fit_transform(raw_matrix)
    n_components = min(6, standardized_data.shape[1])
    pca_clustering = PCA(n_components=n_components, random_state=42)
    pca_data = pca_clustering.fit_transform(standardized_data)
    elbow_data = []
    if k is None:
        k, elbow_data = find_optimal_k(pca_data)
    k = min(k, len(pca_data))
    kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=100, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(pca_data)
    clusters = [[] for _ in range(k)]
    for i, label in enumerate(cluster_labels):
        clusters[label].append(audio_features[i])

    if n_components <= 2:
        pca_2d = pca_data
    else:
        pca_viz = PCA(n_components=2, random_state=42)
        pca_2d = pca_viz.fit_transform(pca_data)

    df_scatter = pd.DataFrame(pca_2d, columns=['PC1', 'PC2'])
    df_scatter['cluster'] = cluster_labels

    scatter_data = []
    for i in range(len(pca_2d)):
        scatter_data.append({
            'x': float(pca_2d[i, 0]),
            'y': float(pca_2d[i, 1]),
            'cluster': int(cluster_labels[i]),
            'track_id': audio_features[i]['id']  # ID Reccobeats
        })

    return {
        'clusters': clusters,
        'k_used': k,
        'elbow_data': elbow_data,
        'scatter_data': scatter_data,
        'cluster_labels': cluster_labels.tolist(),
        'total_tracks': len(audio_features)
    }


def generate_cluster_label(cluster_features: List[Dict]) -> Dict[str, str]:
    """Génère un label descriptif automatique pour un cluster"""
    avg = {
        'tempo': np.mean([t['tempo'] for t in cluster_features]),
        'energy': np.mean([t['energy'] for t in cluster_features]),
        'danceability': np.mean([t['danceability'] for t in cluster_features]),
        'valence': np.mean([t['valence'] for t in cluster_features]),
        'acousticness': np.mean([t['acousticness'] for t in cluster_features]),
        'speechiness': np.mean([t['speechiness'] for t in cluster_features]),
        'instrumentalness': np.mean([t['instrumentalness'] for t in cluster_features]),
        'loudness': np.mean([t['loudness'] for t in cluster_features])
    }
    labels = []
    emoji = "🎵"

    # Logique de Labeling (inchangée)
    if avg['instrumentalness'] > 0.5:
        labels.append("Instrumental")
        emoji = "🎹"
    elif avg['speechiness'] > 0.25:
        labels.append("Rap/Parlé")
        emoji = "🗣️"
    elif avg['acousticness'] > 0.5:
        labels.append("Acoustique")
        emoji = "🎸"
    else:
        labels.append("Électronique")
        emoji = "🎧"

    if avg['energy'] > 0.7:
        labels.append("Énergique")
    elif avg['energy'] < 0.35:
        labels.append("Calme")
        if emoji == "🎵":
            emoji = "🌙"

    if avg['valence'] > 0.6:
        labels.append("Joyeux")
        if emoji in ["🎵", "🎧"]:
            emoji = "😊"
    elif avg['valence'] < 0.35:
        labels.append("Mélancolique")
        if emoji == "🎵":
            emoji = "😔"

    if avg['danceability'] > 0.75:
        labels.append("Dansant")
        if emoji == "🎵":
            emoji = "💃"

    if avg['tempo'] > 140:
        labels.append("Rapide")
        if emoji == "🎵":
            emoji = "⚡"
    elif avg['tempo'] < 90:
        labels.append("Lent")

    name = " ".join(labels[:3])
    energy_desc = "très énergique" if avg['energy'] > 0.7 else "énergique" if avg['energy'] > 0.5 else "calme"
    mood_desc = "joyeux" if avg['valence'] > 0.6 else "neutre" if avg['valence'] > 0.4 else "mélancolique"
    description = f"Morceaux {energy_desc} et {mood_desc}"

    return {
        'emoji': emoji,
        'name': name,
        'description': description
    }


# ============================================================================
# VISUALISATIONS (Couleurs Plotly ajustées pour le thème sombre)
# ============================================================================
def plot_elbow_chart(elbow_data: List[Dict]):
    """Affiche le graphique de la méthode du coude"""
    if not elbow_data:
        return
    df = pd.DataFrame(elbow_data)
    fig = px.line(
        df,
        x='k',
        y='sse',
        markers=True,
        title="Méthode du Coude - Détermination du K optimal",
        labels={'k': 'Nombre de clusters (K)', 'sse': 'SSE (Sum of Squared Errors)'}
    )
    fig.update_traces(
        line=dict(color='#1DB954', width=3),
        marker=dict(size=10, color='#1DB954', line=dict(width=1, color='#FFFFFF'))
    )
    fig.update_layout(
        plot_bgcolor='#121212',
        paper_bgcolor='#121212',
        font=dict(size=12, color='white'),
        title_font_color="#FFFFFF",
        xaxis=dict(gridcolor='#333333', zerolinecolor='#333333'),
        yaxis=dict(gridcolor='#333333', zerolinecolor='#333333'),
        height=400,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_pca_scatter(scatter_data: List[Dict]):
    """Affiche le scatter plot PCA 2D"""
    if not scatter_data:
        return
    df = pd.DataFrame(scatter_data)
    fig = px.scatter(
        df,
        x='x',
        y='y',
        color='cluster',
        title="Visualisation PCA 2D des Clusters",
        labels={'x': 'Composante Principale 1', 'y': 'Composante Principale 2', 'cluster': 'Cluster'},
        color_continuous_scale='Plotly3'
    )
    fig.update_traces(
        marker=dict(size=9, opacity=0.8, line=dict(width=1, color='#121212')),
        selector=dict(mode='markers')
    )
    fig.update_layout(
        plot_bgcolor='#1A1A1A',
        paper_bgcolor='#121212',
        font=dict(size=12, color='white'),
        title_font_color="#FFFFFF",
        xaxis=dict(gridcolor='#333333', zerolinecolor='#333333'),
        yaxis=dict(gridcolor='#333333', zerolinecolor='#333333'),
        legend_title_text='Cluster',
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_cluster_radar(cluster_features: List[Dict], cluster_id: int, cluster_label: str = None):
    """Affiche un radar chart pour un cluster"""
    avg_features = {
        'Danceability': np.mean([t['danceability'] for t in cluster_features]),
        'Energy': np.mean([t['energy'] for t in cluster_features]),
        'Acousticness': np.mean([t['acousticness'] for t in cluster_features]),
        'Valence': np.mean([t['valence'] for t in cluster_features]),
        'Speechiness': np.mean([t['speechiness'] for t in cluster_features]),
        'Instrumentalness': np.mean([t['instrumentalness'] for t in cluster_features])
    }
    categories = list(avg_features.keys())
    values = list(avg_features.values())

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name=cluster_label if cluster_label else f'Cluster {cluster_id}',
        line=dict(color='#1DB954', width=2),
        fillcolor='rgba(29, 185, 84, 0.4)'
    ))

    fig.update_layout(
        polar=dict(
            bgcolor='#1A1A1A',
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                showticklabels=False,
                ticks='',
                gridcolor='#333333',
                linecolor='#333333',
            ),
            angularaxis=dict(
                linecolor='#333333',
                tickfont=dict(size=12, color='white')  # Texte blanc
            ),
        ),
        showlegend=False,
        height=300,
        margin=dict(l=40, r=40, t=40, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )
    return fig


# ============================================================================
# CRÉATION DE PLAYLISTS SPOTIFY (inchangée)
# ============================================================================
def create_spotify_playlist(sp: spotipy.Spotify, cluster_tracks: List[Dict], cluster_name: str,
                            original_playlist_name: str) -> Optional[str]:
    """Crée une nouvelle playlist Spotify avec les morceaux du cluster"""
    try:
        user_id = sp.current_user()['id']
        playlist_name = f"🎧 {original_playlist_name} - {cluster_name}"
        description = f"Cluster généré automatiquement par Clusterify 🎵"

        playlist = sp.user_playlist_create(
            user=user_id,
            name=playlist_name,
            public=False,
            description=description
        )

        track_uris = []
        for track in cluster_tracks:
            href = track.get('href', '')
            if 'spotify.com/track/' in href:
                track_id = href.split('/')[-1]
                track_uris.append(f'spotify:track:{track_id}')
            else:
                track_uris.append(f'spotify:track:{track["id"]}')

        track_uris = list(set(track_uris))

        chunks = chunk_list(track_uris, 100)
        for chunk in chunks:
            sp.playlist_add_items(playlist['id'], chunk)
            sleep_between_requests(0.05)

        return playlist['external_urls']['spotify']
    except Exception as e:
        st.error(f"❌ Erreur lors de la création de la playlist: {e}")
        return None


# ============================================================================
# INTERFACE PRINCIPALE (Modifiée pour le minimalisme)
# ============================================================================
def main():
    st.markdown('<div class="title">Clusterify</div>', unsafe_allow_html=True)
    st.markdown("### Regroupement intelligent de morceaux par **K-means**")
    st.markdown("---")

    with st.sidebar:
        st.header("⚙️ Configuration d'Analyse")

        if st.session_state.sp is None:
            st.info("Connectez-vous à Spotify pour charger vos playlists")
            query_params = st.query_params
            if query_params.get("code"):
                try:
                    token_info = st.session_state.sp_oauth.get_access_token(code=query_params["code"], as_dict=True)
                    st.session_state.token_info = token_info
                    st.session_state.sp = spotipy.Spotify(auth=token_info['access_token'])
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur d'échange de jeton: {e}")
            elif st.button("Se connecter à Spotify", type="primary"):
                st.session_state.sp = get_spotify_client()
                if st.session_state.sp is None:
                    pass
                else:
                    st.rerun()

        else:
            st.success("✅ Connecté à Spotify")
            st.markdown("---")
            st.markdown("#### Options de Clustering")

            cluster_method = st.radio(
                "Méthode de sélection de K",
                ["Auto (Optimal)", "Manuel"],
                key="cluster_method",
                help="Automatique utilise la méthode du coude pour suggérer le meilleur nombre de clusters K."
            )
            k_value = None
            if cluster_method == "Manuel":
                k_value = st.slider("Nombre de clusters (K)", 2, 30, 12, key="k_slider")

            st.markdown("---")
            if st.button("Déconnexion de Spotify"):
                for key in ['sp', 'playlists', 'selected_playlist', 'clustering_results', 'audio_features',
                            'token_info']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()

    if st.session_state.sp is None:
        st.info("Utilisez la barre latérale pour vous connecter et commencer.")
        return

    if not st.session_state.playlists:
        with st.spinner("Chargement de vos playlists..."):
            st.session_state.playlists = fetch_user_playlists(st.session_state.sp)

    if not st.session_state.playlists:
        st.warning("⚠️ Aucune playlist utilisateur trouvée.")
        return

    st.subheader("1. 🎶 Sélection de la Playlist")
    playlist_map = {p['name']: p for p in st.session_state.playlists}
    selected_name = st.selectbox(
        "Choisissez une playlist à analyser (seules les vôtres sont affichées)",
        ["-- Sélectionner --"] + list(playlist_map.keys()),
        key="playlist_selector"
    )

    if selected_name == "-- Sélectionner --":
        return

    selected_playlist = playlist_map[selected_name]
    playlist_id = selected_playlist['id']

    st.markdown("---")

    st.subheader("2. 🚀 Lancer l'Analyse")

    if st.button("✨ Analyser et Regrouper les Morceaux", type="primary", use_container_width=True):

        tracks = fetch_playlist_tracks(st.session_state.sp, playlist_id)
        if not tracks:
            st.error("❌ Impossible de récupérer les morceaux de la playlist")
            return

        spotify_ids = [t['id'] for t in tracks]
        recco_tracks = fetch_reccobeats_track_ids(spotify_ids)
        if not recco_tracks:
            st.error("❌ Impossible de convertir les IDs Spotify vers Reccobeats")
            return

        recco_ids = [t['id'] for t in recco_tracks]
        audio_features = fetch_reccobeats_audio_features(recco_ids)
        if len(audio_features) < 2:
            st.error("❌ Pas assez de données audio pour effectuer le clustering (min. 2 morceaux)")
            return

        st.session_state.audio_features = audio_features
        with st.spinner("🔄 Clustering K-means et réduction de dimension (PCA) en cours..."):
            results = perform_clustering(audio_features, k=k_value)
            st.session_state.clustering_results = results
            st.session_state.selected_playlist = selected_playlist

        st.success(
            f"✅ Clustering terminé - **{results['k_used']} clusters** générés à partir de **{results['total_tracks']} morceaux**.")
        st.balloons()
        st.rerun()

    if st.session_state.clustering_results:
        results = st.session_state.clustering_results
        st.markdown("---")
        st.subheader(f"3. 🗂️ Aperçu des {results['k_used']} Clusters")

        tab_viz, tab_details = st.tabs(["📊 Visualisation", "📋 Détails des Clusters"])

        with tab_viz:
            st.markdown("#### Réduction de Dimension (PCA)")
            plot_pca_scatter(results['scatter_data'])

            if results['elbow_data']:
                st.markdown("#### Courbe du Coude (Elbow Method)")
                plot_elbow_chart(results['elbow_data'])

        with tab_details:
            cols = st.columns(3)
            for idx, cluster in enumerate(results['clusters']):
                with cols[idx % 3]:
                    with st.container(border=False):
                        label_info = generate_cluster_label(cluster)

                        st.markdown(f"""
                        <div class="cluster-card">
                            <h3>{label_info['emoji']} {label_info['name']}</h3>
                            <p><strong>{len(cluster)} morceaux</strong> | {label_info['description']}</p>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown(f"**Profil Audio:**")
                        fig_radar = plot_cluster_radar(cluster, idx + 1, label_info['name'])
                        st.plotly_chart(fig_radar, use_container_width=True)

                        avg_tempo = np.mean([t['tempo'] for t in cluster])
                        avg_energy = np.mean([t['energy'] for t in cluster])
                        avg_danceability = np.mean([t['danceability'] for t in cluster])

                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"""
                            - 🎵 **Tempo:** {avg_tempo:.0f} BPM
                            - ⚡ **Énergie:** {avg_energy:.2f}
                            - 💃 **Dance:** {avg_danceability:.2f}
                            - 😊 **Valence:** {np.mean([t['valence'] for t in cluster]):.2f}
                            - 🎸 **Acoustique:** {np.mean([t['acousticness'] for t in cluster]):.2f}
                            """, unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"""
                            - 🎹 **Instrumental:** {np.mean([t['instrumentalness'] for t in cluster]):.2f}
                            - 🗣️ **Speechiness:** {np.mean([t['speechiness'] for t in cluster]):.2f}
                            - 🎤 **Liveness:** {np.mean([t['liveness'] for t in cluster]):.2f}
                            - 🔊 **Loudness:** {np.mean([t['loudness'] for t in cluster]):.1f} dB
                            """, unsafe_allow_html=True)

                        if st.button(
                                f"💾 Créer playlist '{label_info['name']}'",
                                key=f"create_playlist_{idx}",
                                use_container_width=True
                        ):
                            with st.spinner(f"Création de la playlist pour {label_info['name']}..."):
                                playlist_url = create_spotify_playlist(
                                    st.session_state.sp,
                                    cluster,
                                    label_info['name'],
                                    st.session_state.selected_playlist['name']
                                )
                                if playlist_url:
                                    st.success("✅ Playlist créée!")
                                    st.link_button(
                                        "Ouvrir dans Spotify",
                                        url=playlist_url,
                                        type="primary",
                                        use_container_width=True
                                    )

                                else:
                                    st.error("❌ Échec de la création de la playlist.")

                        with st.expander(f"Voir les morceaux ({len(cluster)})"):
                            track_data = []
                            for track in cluster[:20]:
                                track_data.append({'ID Reccobeats': track['id'][:15] + '...'})

                            df_tracks = pd.DataFrame(track_data)
                            st.dataframe(
                                df_tracks,
                                hide_index=True,
                                use_container_width=True,
                                column_config={"ID Reccobeats": st.column_config.Column(width="medium")}
                            )
                            if len(cluster) > 20:
                                st.caption(f"... et {len(cluster) - 20} autres morceaux")

                        st.markdown("---")


if __name__ == "__main__":
    main()