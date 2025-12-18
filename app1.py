import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import re
import io
import zipfile
from scipy.stats import gaussian_kde
from scipy.ndimage import gaussian_filter
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 1. 初始化会话状态 (图表池)
# ==========================================
if 'plot_gallery' not in st.session_state:
    st.session_state.plot_gallery = {}  # 格式: { "文件名": bytes_data }

# ==========================================
# 2. 工具函数 (新增 ZIP 和 暂存逻辑)
# ==========================================

def save_to_gallery(fig, name, fmt="png", dpi=300):
    """将当前画布保存到全局暂存池"""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches='tight')
    # 为了防止重名，加上一个简单的索引或时间戳
    unique_name = f"{name}_{len(st.session_state.plot_gallery)+1}.{fmt}"
    st.session_state.plot_gallery[unique_name] = buf.getvalue()
    st.toast(f"✅ 已存入导出队列: {unique_name}")

def create_zip_download(gallery_dict):
    """创建 ZIP 压缩包"""
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zip_file:
        for name, data in gallery_dict.items():
            zip_file.writestr(name, data)
    return zip_buf.getvalue()

# --- 原有的解析函数保持不变 (parse_color, read_xvg, parse_xpm, apply_spines) ---
# [此处省略之前定义的工具函数以节省空间，功能逻辑完全一致]
def parse_color_input(color_str):
    if not color_str: return None
    raw_colors = [c.strip() for c in color_str.split(";")]
    processed_colors = []
    for c in raw_colors:
        if c.startswith("#"): processed_colors.append(c)
        elif "," in c:
            try:
                nums = [float(x.strip()) for x in c.split(',')]
                if any(v > 1.0 for v in nums): nums = [v / 255.0 for v in nums]
                processed_colors.append(tuple(nums))
            except: continue
        else: processed_colors.append(c)
    return processed_colors if processed_colors else None

def read_xvg(file_obj):
    file_obj.seek(0)
    content = file_obj.read().decode('utf-8')
    data = []
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith(("@", "#")): continue
        parts = line.split()
        if len(parts) >= 2:
            try: data.append((float(parts[0]), float(parts[1])))
            except: continue
    return pd.DataFrame(data, columns=["x", "y"])

def parse_xpm(file_obj):
    file_obj.seek(0)
    content = file_obj.read().decode('utf-8')
    lines = [l.strip() for l in content.splitlines() if l.strip()]
    header_line = next((l for l in lines if l.startswith('"') and l[1].isdigit()), None)
    if not header_line: return None
    header_vals = header_line.replace('"', '').replace(',', '').split()
    width, height, num_colors, cpp = map(int, header_vals[:4])
    header_index = lines.index(header_line)
    color_map = {}
    color_lines = lines[header_index + 1 : header_index + 1 + num_colors]
    for i, cl in enumerate(color_lines):
        token = cl.split()[0].strip('"')
        m = re.search(r'/\*\s*"?([-+]?[0-9]*\.?[0-9]+)"?\s*\*/', cl)
        color_map[token] = float(m.group(1)) if m else float(i)
    data_lines = []
    for l in lines[header_index + 1 + num_colors :]:
        if l.startswith('"'):
            row = l.strip('"').rstrip('",')
            tokens = [row[j : j + cpp] for j in range(0, len(row), cpp)]
            data_lines.append(tokens)
            if len(data_lines) == height: break
    return np.array([[color_map[t] for t in row] for row in data_lines], dtype=float)

def apply_spines(ax, show_top, show_right):
    ax.spines['top'].set_visible(show_top)
    ax.spines['right'].set_visible(show_right)

# ==========================================
# 3. 增强版下载与暂存 UI
# ==========================================

def show_enhanced_download_ui(fig, default_name="plot"):
    """提供单张下载和存入队列的功能"""
    with st.expander("💾 Export & Queue Options"):
        c1, c2, c3 = st.columns([2, 1, 1])
        fmt = c1.selectbox("Format", ["png", "pdf", "eps"], key=f"fmt_{default_name}")
        dpi = c2.number_input("DPI", value=300, key=f"dpi_{default_name}")
        fname = c3.text_input("Filename", value=default_name, key=f"name_{default_name}")
        
        col_dl, col_q = st.columns(2)
        
        # 单张下载
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches='tight')
        col_dl.download_button(
            label=f"Direct Download {fmt.upper()}", 
            data=buf.getvalue(), 
            file_name=f"{fname}.{fmt}",
            use_container_width=True
        )
        
        # 存入一键导出队列
        if col_q.button("➕ Add to Export Queue", use_container_width=True, key=f"btn_q_{default_name}"):
            save_to_gallery(fig, fname, fmt, dpi)

# ==========================================
# 4. 导出中心页面 (Gallery Page)
# ==========================================

def page_export_center():
    st.header("📦 Export Center")
    if not st.session_state.plot_gallery:
        st.info("Your export queue is empty. Go to analysis pages and click 'Add to Export Queue'!")
        return

    st.write(f"You have **{len(st.session_state.plot_gallery)}** plots ready for export.")
    
    # 一键下载 ZIP
    zip_data = create_zip_download(st.session_state.plot_gallery)
    st.download_button(
        label="🚀 DOWNLOAD ALL AS ZIP",
        data=zip_data,
        file_name="md_analysis_reports.zip",
        mime="application/zip",
        use_container_width=True,
        type="primary"
    )
    
    if st.button("🗑️ Clear All Cache"):
        st.session_state.plot_gallery = {}
        st.rerun()

    st.markdown("---")
    # 预览缓存图
    st.subheader("Preview Gallery")
    cols = st.columns(3)
    for i, (name, data) in enumerate(st.session_state.plot_gallery.items()):
        with cols[i % 3]:
            st.image(data, caption=name, use_container_width=True)
            if st.button(f"Remove {i}", key=f"rm_{i}"):
                del st.session_state.plot_gallery[name]
                st.rerun()

# ==========================================
# 5. 各页面逻辑 (集成暂存按钮)
# ==========================================
# [此处集成原有的 page_decomp, page_gmx, page_3d_fes，只需将 show_download_ui 替换为 show_enhanced_download_ui]

def page_decomp(all_files):
    st.header("🧬 MMPBSA Residue Decomposition")
    valid_files = [f for f in all_files if f.name.endswith(('.dat', '.csv', '.txt'))]
    if not valid_files:
        st.warning("Please upload files first!"); return
    
    col1, col2 = st.columns([1, 2])
    with col1:
        selected_name = st.selectbox("Select Result", [f.name for f in valid_files])
        target_file = next(f for f in valid_files if f.name == selected_name)
        cutoff = st.number_input("Cutoff", value=0.5); neg_c = st.color_picker("Neg", "#8AB6C3"); pos_c = st.color_picker("Pos", "#DE935F")
        lig_tags = st.text_input("Ligand Tags", "UNK,MOL,LIG")
        with st.expander("Canvas"):
            f_w = st.slider("Width", 4.0, 15.0, 8.0); f_h = st.slider("Height", 3.0, 10.0, 5.0)
            s_top = st.checkbox("Top", value=False); s_right = st.checkbox("Right", value=False)
            
    target_file.seek(0); df = pd.read_csv(target_file, sep=r",", engine='python')
    grouped = df.groupby("Residue").agg(mean_G=("TOTAL", "mean"), std_G=("TOTAL", "std")).reset_index()
    tags = [t.strip() for t in lig_tags.split(",")]
    mask_lig = grouped["Residue"].apply(lambda x: any(tag in str(x) for tag in tags))
    key_res = grouped[(abs(grouped["mean_G"]) > cutoff) & (~mask_lig)].copy()
    key_res["Label"] = key_res["Residue"].apply(lambda x: (x.split(":")[-2] + x.split(":")[-1]) if ":" in str(x) else str(x))
    key_res = key_res.sort_values("mean_G").reset_index(drop=True)

    with col2:
        fig, ax = plt.subplots(figsize=(f_w, f_h))
        norm = mcolors.TwoSlopeNorm(vmin=min(key_res["mean_G"].min(), -0.1), vcenter=0, vmax=max(key_res["mean_G"].max(), 0.1))
        cmap = mcolors.LinearSegmentedColormap.from_list("c", [neg_c, "#FFFFFF", pos_c])
        ax.bar(key_res["Label"], key_res["mean_G"], yerr=key_res["std_G"], color=[cmap(norm(v)) for v in key_res["mean_G"]], edgecolor="black", capsize=3)
        plt.xticks(rotation=45, ha="right"); ax.set_ylabel("ΔG (kcal/mol)", fontweight="bold")
        apply_spines(ax, s_top, s_right); st.pyplot(fig)
        show_enhanced_download_ui(fig, "mmpbsa_decomp")

def page_gmx(all_files):
    st.header("📊 GROMACS Ultimate Plotter")
    valid_files = [f for f in all_files if f.name.endswith(('.xvg', '.csv', '.xpm'))]
    if not valid_files: st.warning("Upload files in sidebar!"); return
    mode = st.radio("Mode", ["Line Plot", "2D Heatmap", "2D FEL (KDE)"], horizontal=True)
    selected_names = st.multiselect("Select Files", [f.name for f in valid_files])
    selected_files = [f for f in valid_files if f.name in selected_names]

    if selected_files:
        with st.expander("🎨 Customization", expanded=True):
            c1, c2 = st.columns(2); custom_xlabel = c1.text_input("X-axis"); custom_ylabel = c2.text_input("Y-axis")
            custom_legend = st.text_input("Legends (;) "); custom_colors = st.text_input("Colors (;) ")
            sc1, sc2, sc3 = st.columns(3); x_scale = sc1.number_input("X Scale", 1.0); y_scale = sc2.number_input("Y Scale", 1.0); smooth = sc3.slider("Smooth", 0, 100, 0)
            cc1, cc2, cc3, cc4 = st.columns(4); f_w = cc1.slider("W", 3.0, 15.0, 8.0); f_h = cc2.slider("H", 2.0, 10.0, 5.0); s_top = cc3.checkbox("Top", False); s_right = cc4.checkbox("Right", False)

        legend_list = [l.strip() for l in custom_legend.split(";")] if custom_legend else []
        color_palette = parse_color_input(custom_colors)

        if mode == "Line Plot":
            fig, ax = plt.subplots(figsize=(f_w, f_h))
            for i, f in enumerate(selected_files):
                f.seek(0); df = read_xvg(f) if f.name.endswith(".xvg") else pd.read_csv(f)
                df['x'] *= x_scale; df['y'] *= y_scale
                if smooth > 1: df['y'] = df['y'].rolling(window=smooth, center=True).mean()
                label = legend_list[i] if i < len(legend_list) else f.name
                color = color_palette[i] if (color_palette and i < len(color_palette)) else None
                ax.plot(df['x'], df['y'], label=label, color=color, linewidth=1.5)
            ax.set_xlabel(custom_xlabel or "X"); ax.set_ylabel(custom_ylabel or "Y"); ax.legend(); apply_spines(ax, s_top, s_right)
            st.pyplot(fig); show_enhanced_download_ui(fig, "gmx_line")
        # [Heatmap and FEL logic same as before, but use show_enhanced_download_ui]
        elif mode == "2D Heatmap":
            for i, f in enumerate(selected_files):
                if f.name.endswith(".xpm"):
                    matrix = parse_xpm(f)
                    fig, ax = plt.subplots(figsize=(f_w, f_h))
                    sns.heatmap(matrix, cmap="viridis", ax=ax)
                    apply_spines(ax, s_top, s_right); st.pyplot(fig)
                    show_enhanced_download_ui(fig, f"heatmap_{i}")
        elif mode == "2D FEL (KDE)":
            temp = st.number_input("Temp", 300.0)
            for i, f in enumerate(selected_files):
                if f.name.endswith(".xpm"): continue
                df = read_xvg(f)
                x, y = df['x'].values * x_scale, df['y'].values * y_scale
                k = gaussian_kde(np.vstack([x, y])); xi, yi = np.mgrid[x.min():x.max():100j, y.min():y.max():100j]
                zi = k(np.vstack([xi.flatten(), yi.flatten()])).reshape(xi.shape); G = -0.008314 * temp * np.log(zi / zi.max())
                fig, ax = plt.subplots(figsize=(f_w, f_h))
                cp = ax.contourf(xi, yi, G, levels=15, cmap="Blues_r")
                plt.colorbar(cp); apply_spines(ax, s_top, s_right); st.pyplot(fig)
                show_enhanced_download_ui(fig, f"fel_{i}")

def page_3d_fes(all_files):
    st.header("⛰️ 3D Free Energy Surface")
    valid_files = [f for f in all_files if f.name.endswith('.xpm')]
    if not valid_files: st.warning("Upload .xpm!"); return
    selected_name = st.selectbox("Select XPM", [f.name for f in valid_files])
    target_file = next(f for f in valid_files if f.name == selected_name)
    with st.sidebar:
        x_lab = st.text_input("X-Axis", "PC1"); y_lab = st.text_input("Y-Axis", "PC2"); z_lab = st.text_input("Z-Axis", "Energy")
        f_w = st.slider("3D W", 5.0, 15.0, 10.0); f_h = st.slider("3D H", 5.0, 12.0, 8.0); elev = st.slider("Elev", 0, 90, 45); azim = st.slider("Azim", 0, 360, 230)
        smooth_sigma = st.slider("Sigma", 0.0, 5.0, 1.0); is_boxed = st.checkbox("Box", True)
    matrix = parse_xpm(target_file)
    if smooth_sigma > 0: matrix = gaussian_filter(matrix, sigma=smooth_sigma)
    X, Y = np.meshgrid(np.linspace(0, 1, matrix.shape[1]), np.linspace(0, 1, matrix.shape[0]))
    fig = plt.figure(figsize=(f_w, f_h)); ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, matrix, cmap="turbo", edgecolor='none', alpha=0.9)
    ax.set_xlabel(x_lab); ax.set_ylabel(y_lab); ax.set_zlabel(z_lab); ax.view_init(elev=elev, azim=azim)
    if not is_boxed: ax.set_axis_off()
    fig.colorbar(surf, shrink=0.5, aspect=10); st.pyplot(fig)
    show_enhanced_download_ui(fig, "3d_fes")

# ==========================================
# 6. 主程序入口
# ==========================================

def main():
    st.set_page_config(page_title="MD Toolkit Pro", layout="wide", page_icon="🧪")
    
    st.sidebar.title("📁 Global File Manager")
    uploaded_files = st.sidebar.file_uploader("Upload all MD data files", accept_multiple_files=True)
    
    st.sidebar.markdown("---")
    st.sidebar.title("🚀 Navigation")
    # 增加导出中心导航
    choice = st.sidebar.radio("Go to", [
        "MMPBSA Decomposition", 
        "GROMACS Ultimate Plotter", 
        "3D FES Visualizer",
        "📦 Export Center"
    ])

    if choice == "📦 Export Center":
        page_export_center()
    elif not uploaded_files:
        st.info("👋 Welcome! Please upload your files in the **sidebar**.")
    else:
        if choice == "MMPBSA Decomposition": page_decomp(uploaded_files)
        elif choice == "GROMACS Ultimate Plotter": page_gmx(uploaded_files)
        elif choice == "3D FES Visualizer": page_3d_fes(uploaded_files)

if __name__ == "__main__":
    main()