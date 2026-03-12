import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator
import seaborn as sns
from pathlib import Path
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

    # 轻量的内存膨胀提示（不改变任何功能）
    try:
        total_bytes = sum(len(v) for v in st.session_state.plot_gallery.values())
        total_mb = total_bytes / (1024 * 1024)
        if total_mb > 300:
            st.warning(f"⚠️ Export Queue 已超过 {total_mb:.1f} MB，可能占用较多内存。建议降低 DPI 或清理队列。")
    except Exception:
        pass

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


def _coerce_xy_df(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a DataFrame has numeric 'x' and 'y' columns.
    - If 'x'/'y' exist, use them.
    - Else, try case-insensitive match ('X','Y').
    - Else, fall back to the first two columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["x", "y"])

    # Normalize column names
    cols = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols
    lower_to_col = {c.lower(): c for c in df.columns}

    if "x" in lower_to_col and "y" in lower_to_col:
        xcol = lower_to_col["x"]; ycol = lower_to_col["y"]
        out = df[[xcol, ycol]].copy()
        out.columns = ["x", "y"]
    else:
        # Fallback: first two columns
        if df.shape[1] < 2:
            raise ValueError("Need at least two columns for X/Y data.")
        out = df.iloc[:, :2].copy()
        out.columns = ["x", "y"]

    # Coerce to numeric
    out["x"] = pd.to_numeric(out["x"], errors="coerce")
    out["y"] = pd.to_numeric(out["y"], errors="coerce")
    out = out.dropna(subset=["x", "y"])
    return out


def read_xy_file(file_obj) -> pd.DataFrame:
    """Read a file as a 2-column (x,y) dataframe.
    Supports .xvg and .csv (and csv-like text)."""
    file_obj.seek(0)
    if getattr(file_obj, "name", "").lower().endswith(".xvg"):
        return read_xvg(file_obj)

    # CSV / delimited text
    file_obj.seek(0)
    try:
        df = pd.read_csv(file_obj)
    except Exception:
        # Try auto-detect delimiter
        file_obj.seek(0)
        df = pd.read_csv(file_obj, sep=None, engine="python")
    return _coerce_xy_df(df)


def read_table_auto(file_obj) -> pd.DataFrame:
    """Robust table reader for MMPBSA residue decomposition exports.
    Tries to auto-detect separators for .csv/.dat/.txt."""
    file_obj.seek(0)
    try:
        df = pd.read_csv(file_obj, sep=None, engine="python")
    except Exception:
        file_obj.seek(0)
        df = pd.read_csv(file_obj, delim_whitespace=True, engine="python")
    # Strip column names
    df.columns = [str(c).strip() for c in df.columns]
    return df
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

def apply_tick_intervals(ax, x_interval=None, y_interval=None):
    if x_interval is not None and x_interval > 0:
        ax.xaxis.set_major_locator(MultipleLocator(x_interval))
    if y_interval is not None and y_interval > 0:
        ax.yaxis.set_major_locator(MultipleLocator(y_interval))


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
            is_image = name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
            if is_image:
                try:
                    st.image(data, caption=name, use_container_width=True)
                except Exception as e:
                    st.error(f"❌ Error displaying {name}")
            else:
                # 2. 如果是 PDF/EPS 等矢量图，显示提示信息代替图片
                # 获取扩展名
                ext = name.split('.')[-1].upper() if '.' in name else "FILE"
                st.info(f"📄 **{ext} File**\n\n{name}\n\n(Preview unavailable for vector formats)")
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
        st.warning("Please upload files first!")
        return

    col1, col2 = st.columns([1, 2])
    with col1:
        selected_name = st.selectbox("Select Result", [f.name for f in valid_files])
        target_file = next(f for f in valid_files if f.name == selected_name)

        cutoff = st.number_input("Cutoff", value=0.5)
        neg_c = st.color_picker("Neg", "#8AB6C3")
        pos_c = st.color_picker("Pos", "#DE935F")

        lig_tags = st.text_input("Ligand Tags", "UNK,MOL,LIG")

        with st.expander("Canvas"):
            f_w = st.slider("Width", 4.0, 15.0, 8.0)
            f_h = st.slider("Height", 3.0, 10.0, 5.0)
            s_top = st.checkbox("Top", value=False)
            s_right = st.checkbox("Right", value=False)

    # ✅ Bugfix: 支持 .dat/.txt（自动识别分隔符）
    try:
        df = read_table_auto(target_file)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        return

    # ✅ 兼容列名前后空格/大小写
    df.columns = [str(c).strip() for c in df.columns]
    colmap = {c.lower(): c for c in df.columns}
    residue_col = colmap.get("residue")
    total_col = colmap.get("total")

    if residue_col is None or total_col is None:
        st.error("File must contain columns: 'Residue' and 'TOTAL'.")
        st.write("Detected columns:", list(df.columns))
        return

    # 计算均值/方差
    grouped = (
        df.groupby(residue_col)
          .agg(mean_G=(total_col, "mean"), std_G=(total_col, "std"))
          .reset_index()
          .rename(columns={residue_col: "Residue"})
    )
    grouped["std_G"] = grouped["std_G"].fillna(0.0)

    tags = [t.strip() for t in lig_tags.split(",") if t.strip()]
    if tags:
        mask_lig = grouped["Residue"].apply(lambda x: any(tag in str(x) for tag in tags))
    else:
        mask_lig = pd.Series(False, index=grouped.index)

    key_res = grouped[(grouped["mean_G"].abs() > cutoff) & (~mask_lig)].copy()

    # ✅ Bugfix: 无 residue 通过 cutoff 时不崩溃
    if key_res.empty:
        with col2:
            st.warning("No residues pass the cutoff (after ligand filtering). Try lowering the cutoff.")
            st.dataframe(grouped.sort_values("mean_G"))
        return

    key_res["Label"] = key_res["Residue"].apply(
        lambda x: (str(x).split(":")[-2] + str(x).split(":")[-1]) if ":" in str(x) else str(x)
    )
    key_res = key_res.sort_values("mean_G").reset_index(drop=True)

    with col2:
        fig, ax = plt.subplots(figsize=(f_w, f_h))
        norm = mcolors.TwoSlopeNorm(
            vmin=min(float(key_res["mean_G"].min()), -0.1),
            vcenter=0,
            vmax=max(float(key_res["mean_G"].max()), 0.1),
        )
        cmap = mcolors.LinearSegmentedColormap.from_list("c", [neg_c, "#FFFFFF", pos_c])
        ax.bar(
            key_res["Label"],
            key_res["mean_G"],
            yerr=key_res["std_G"],
            color=[cmap(norm(v)) for v in key_res["mean_G"]],
            edgecolor="black",
            capsize=3,
        )
        plt.xticks(rotation=45, ha="right")
        ax.set_ylabel("ΔG (kcal/mol)", fontweight="bold")
        apply_spines(ax, s_top, s_right)
        st.pyplot(fig)
        show_enhanced_download_ui(fig, "mmpbsa_decomp")
def page_gmx(all_files):
    st.header("📊 GROMACS Ultimate Plotter")
    valid_files = [f for f in all_files if f.name.endswith(('.xvg', '.csv', '.xpm'))]
    if not valid_files:
        st.warning("Upload files in sidebar!")
        return

    mode = st.radio("Mode", ["Line Plot", "2D Heatmap", "2D FEL (KDE)"], horizontal=True)
    selected_names = st.multiselect("Select Files", [f.name for f in valid_files])
    selected_files = [f for f in valid_files if f.name in selected_names]

    if not selected_files:
        return

    with st.expander("🎨 Customization", expanded=True):
        c1, c2 = st.columns(2)
        custom_xlabel = c1.text_input("X-axis")
        custom_ylabel = c2.text_input("Y-axis")

        custom_legend = st.text_input("Legends (;) ")
        custom_colors = st.text_input("Colors (;) ")

        # ✅ Bugfix: 默认缩放因子应为 1.0，避免把数据乘成 0
        sc1, sc2, sc3 = st.columns(3)
        x_scale = sc1.number_input("X Scale", value=1.0)
        y_scale = sc2.number_input("Y Scale", value=1.0)
        smooth = sc3.slider("Smooth", 0, 100, 0)

        tc1, tc2 = st.columns(2)
        x_tick_interval = tc1.number_input("X Tick Interval (0=Auto)", min_value=0.0, value=0.0, step=0.1)
        y_tick_interval = tc2.number_input("Y Tick Interval (0=Auto)", min_value=0.0, value=0.0, step=0.1)

        cc1, cc2, cc3, cc4 = st.columns(4)
        f_w = cc1.slider("Width", 4.0, 15.0, 8.0)
        f_h = cc2.slider("Height", 3.0, 10.0, 5.0)
        s_top = cc3.checkbox("Top", False)
        s_right = cc4.checkbox("Right", False)

    legend_list = [l.strip() for l in custom_legend.split(";")] if custom_legend else []
    color_palette = parse_color_input(custom_colors)

    if mode == "Line Plot":
        fig, ax = plt.subplots(figsize=(f_w, f_h))
        for i, f in enumerate(selected_files):
            if f.name.endswith(".xpm"):
                st.info(f"Skip XPM in Line Plot: {f.name}")
                continue

            try:
                df = read_xy_file(f)
            except Exception as e:
                st.error(f"Failed to read {f.name}: {e}")
                continue

            df["x"] = df["x"] * x_scale
            df["y"] = df["y"] * y_scale
            if smooth > 1:
                df["y"] = df["y"].rolling(window=smooth, center=True).mean()

            label = legend_list[i] if i < len(legend_list) else f.name
            color = color_palette[i] if (color_palette and i < len(color_palette)) else None
            ax.plot(df["x"], df["y"], label=label, color=color, linewidth=1.5)

        ax.set_xlabel(custom_xlabel or "X")
        ax.set_ylabel(custom_ylabel or "Y")
        apply_tick_intervals(
            ax,
            x_tick_interval if x_tick_interval > 0 else None,
            y_tick_interval if y_tick_interval > 0 else None,
        )
        ax.legend(loc='upper right')
        apply_spines(ax, s_top, s_right)
        st.pyplot(fig)
        show_enhanced_download_ui(fig, "gmx_line")

    elif mode == "2D Heatmap":
        for i, f in enumerate(selected_files):
            if not f.name.endswith(".xpm"):
                continue
            matrix = parse_xpm(f)
            if matrix is None:
                st.error(f"Failed to parse XPM: {f.name}")
                continue
            fig, ax = plt.subplots(figsize=(f_w, f_h))
            sns.heatmap(matrix, cmap="viridis", ax=ax)
            apply_spines(ax, s_top, s_right)
            st.pyplot(fig)
            show_enhanced_download_ui(fig, f"heatmap_{i}")

    elif mode == "2D FEL (KDE)":
        temp = st.number_input("Temp", 300.0)

        for i, f in enumerate(selected_files):
            if f.name.endswith(".xpm"):
                continue

            # ✅ Bugfix: CSV 也要能读（不应强制 read_xvg）
            try:
                df = read_xy_file(f)
            except Exception as e:
                st.error(f"Failed to read {f.name}: {e}")
                continue

            if df.empty:
                st.warning(f"No usable data in {f.name}")
                continue

            x = df["x"].values * x_scale
            y = df["y"].values * y_scale

            try:
                k = gaussian_kde(np.vstack([x, y]))
                xi, yi = np.mgrid[x.min():x.max():100j, y.min():y.max():100j]
                zi = k(np.vstack([xi.flatten(), yi.flatten()])).reshape(xi.shape)

                # ✅ Bugfix: 防止 log(0) -> inf
                zi = np.clip(zi, 1e-300, None)
                zi_max = float(np.max(zi))
                if zi_max <= 0:
                    st.error(f"Invalid KDE density for {f.name}")
                    continue

                G = -0.008314 * float(temp) * np.log(zi / zi_max)
                G = np.where(np.isfinite(G), G, np.nan)

            except Exception as e:
                st.error(f"KDE failed for {f.name}: {e}")
                continue

            fig, ax = plt.subplots(figsize=(f_w, f_h))
            cp = ax.contourf(xi, yi, G, levels=15, cmap="Blues_r")
            plt.colorbar(cp)
            ax.set_xlabel(custom_xlabel or "X")
            ax.set_ylabel(custom_ylabel or "Y")
            apply_spines(ax, s_top, s_right)
            st.pyplot(fig)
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
    zmin = np.nanmin(matrix)
    zmax = np.nanmax(matrix)
    ax.set_zlim(zmin, zmax)  # 确保 offset 在 z 轴范围内
    ax.contourf(
        X, Y, matrix,
        zdir='z',
        offset=zmin,      # 投影到底面
        levels=40,
        cmap="turbo",
        alpha=0.75
    )

    ax.set_xlabel(x_lab); ax.set_ylabel(y_lab); ax.set_zlabel(z_lab); ax.view_init(elev=elev, azim=azim)
    if not is_boxed: ax.set_axis_off()
    fig.colorbar(surf, shrink=0.5, aspect=10); st.pyplot(fig)
    show_enhanced_download_ui(fig, "3d_fes")


# ==========================================
# 5.5 批量自动出图（Batch Auto Plot）
# ==========================================
import json
import fnmatch
import os

def _cfg_get(cfg: dict, path: str, default=None):
    """Get nested config value by dot-path, e.g. 'gmx_line.x_scale'."""
    if not isinstance(cfg, dict) or not path:
        return default
    cur = cfg
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur

def load_plot_config(cfg_file):
    """
    Load config file (JSON or YAML if pyyaml available).
    Returns dict or None.
    """
    if cfg_file is None:
        return None
    name = getattr(cfg_file, "name", "config").lower()
    raw = cfg_file.read()
    # allow re-read later
    cfg_file.seek(0)

    # JSON
    if name.endswith(".json"):
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return json.loads(raw.decode("utf-8", errors="ignore"))

    # YAML (optional)
    if name.endswith((".yml", ".yaml")):
        try:
            import yaml  # type: ignore
        except Exception:
            st.error("YAML config requires 'pyyaml'. Please use JSON (.json) config instead, or install pyyaml.")
            return None
        try:
            return yaml.safe_load(raw.decode("utf-8"))
        except Exception:
            return yaml.safe_load(raw.decode("utf-8", errors="ignore"))

    # fallback: try JSON
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        st.error("Unsupported config format. Please upload a .json (recommended) or .yml/.yaml (requires pyyaml).")
        return None

def _match_uploaded_files(uploaded_files, patterns=None, exts=None):
    """
    Filter Streamlit UploadedFile list by fnmatch patterns and/or file extensions.
    - patterns: list[str] like ['*.xvg', 'rmsd_*']
    - exts: tuple like ('.xvg', '.csv')
    """
    files = uploaded_files or []
    out = []
    for f in files:
        n = getattr(f, "name", "")
        nl = n.lower()
        if exts and not nl.endswith(exts):
            continue
        if patterns:
            ok = any(fnmatch.fnmatch(n, p) or fnmatch.fnmatch(nl, p.lower()) for p in patterns)
            if not ok:
                continue
        out.append(f)
    return out

def _as_list(v):
    if v is None:
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, tuple):
        return list(v)
    if isinstance(v, str):
        # allow semicolon-separated too
        if ";" in v:
            return [x.strip() for x in v.split(";") if x.strip()]
        return [v]
    return [v]

def _task_list_from_config(cfg: dict):
    """
    Support two schemas:
    1) New schema:
       {
         "batch": {...},
         "tasks": [ {"type": "gmx_line", ...}, ... ]
       }
    2) Legacy-per-page schema:
       { "gmx_line": {...}, "gmx_fel": {...}, ... }
       -> converted to tasks automatically.
    """
    if not isinstance(cfg, dict):
        return []

    if isinstance(cfg.get("tasks"), list) and cfg["tasks"]:
        return cfg["tasks"]

    # legacy keys -> task(s)
    tasks = []
    for key, ttype in [
        ("gmx_line", "gmx_line"),
        ("gmx_fel", "gmx_fel"),
        ("gmx_heatmap", "gmx_heatmap"),
        ("fes_3d", "fes_3d"),
        ("mmpbsa_decomp", "mmpbsa_decomp"),
    ]:
        if isinstance(cfg.get(key), dict):
            t = dict(cfg[key])
            t.setdefault("type", ttype)
            tasks.append(t)
    return tasks

def _batch_add(fig, name: str, cfg: dict, task: dict):
    """Save plot(s) to export queue using task/global export settings.

    Supports either:
      - export.fmt: "png" (single)
      - export.fmts: ["png","pdf","eps"] (multiple)
    Precedence: task.export.* overrides cfg.batch.export.*
    """
    fmts = _cfg_get(task, "export.fmts", None) or _cfg_get(cfg, "batch.export.fmts", None)
    if fmts is None:
        fmts = _cfg_get(task, "export.fmt", None) or _cfg_get(cfg, "batch.export.fmt", None) or "png"

    # normalize to list[str]
    if isinstance(fmts, str):
        fmts_list = [x.strip().lstrip(".") for x in fmts.split(",") if x.strip()]
    elif isinstance(fmts, (list, tuple)):
        fmts_list = [str(x).strip().lstrip(".") for x in fmts if str(x).strip()]
    else:
        fmts_list = ["png"]

    dpi = _cfg_get(task, "export.dpi", None) or _cfg_get(cfg, "batch.export.dpi", None) or 300

    for fmt in fmts_list:
        save_to_gallery(fig, name, fmt=fmt, dpi=int(dpi))

def page_batch_auto_plot(all_files, cfg: dict):
    st.header("🤖 Batch Auto Plot (Config-driven)")
    if not all_files:
        st.warning("Please upload your data files in the sidebar first.")
        return
    if not cfg:
        st.warning("Please upload a config file (.json recommended) in the sidebar first.")
        return

    tasks = _task_list_from_config(cfg)
    if not tasks:
        st.error("No tasks found in config. Please add a 'tasks' list or per-page sections (gmx_line/gmx_fel/...).")
        return

    # Optional queue management
    c0, c1, c2 = st.columns([1, 1, 2])
    clear_before = c0.checkbox("Clear Export Queue before run", value=bool(_cfg_get(cfg, "batch.clear_queue_before_run", False)))
    dry_run = c1.checkbox("Dry run (do not add to queue)", value=False)
    c2.caption("Dry run will only validate & preview matched files; no plots are queued.")

    # Show matched files per task
    st.subheader("Tasks preview")
    preview_rows = []
    for idx, task in enumerate(tasks):
        ttype = str(task.get("type", "")).strip()
        name = str(task.get("name", f"task_{idx+1}")).strip()
        patterns = _as_list(task.get("files", None))
        matched = []

        if ttype in ("gmx_line", "gmx_fel"):
            matched = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xvg", ".csv", ".txt", ".dat"))
        elif ttype == "gmx_heatmap":
            matched = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xpm",))
        elif ttype == "fes_3d":
            matched = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xpm",))
        elif ttype == "mmpbsa_decomp":
            matched = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".csv", ".dat", ".txt"))
        else:
            matched = []

        preview_rows.append((idx, ttype, name, patterns, [f.name for f in matched]))

    for idx, ttype, name, patterns, files in preview_rows:
        with st.expander(f"Task {idx+1}: {ttype} — {name}", expanded=(idx == 0)):
            st.write("File patterns:", patterns or "(not set; will use all eligible uploaded files)")
            if files:
                st.write(f"Matched files ({len(files)}):")
                st.code("\n".join(files))
            else:
                st.warning("No files matched this task.")

    # Run batch
    if st.button("🚀 Run Batch Auto Plot", type="primary", use_container_width=True):
        if clear_before:
            st.session_state.plot_gallery = {}

        added = 0
        errors = 0

        for idx, task in enumerate(tasks):
            ttype = str(task.get("type", "")).strip()
            tname = str(task.get("name", f"task_{idx+1}")).strip()

            patterns = _as_list(task.get("files", None))

            if ttype == "gmx_line":
                files = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xvg", ".csv", ".txt", ".dat"))
                if not files:
                    st.warning(f"[{tname}] No files matched.")
                    continue

                combine = bool(task.get("combine", True))
                x_scale = float(task.get("x_scale", _cfg_get(cfg, "gmx_line.x_scale", 1.0)))
                y_scale = float(task.get("y_scale", _cfg_get(cfg, "gmx_line.y_scale", 1.0)))
                smooth = int(task.get("smooth", _cfg_get(cfg, "gmx_line.smooth", 0)))
                x_tick_interval = float(task.get("x_tick_interval", _cfg_get(cfg, "gmx_line.x_tick_interval", 0.0)))
                y_tick_interval = float(task.get("y_tick_interval", _cfg_get(cfg, "gmx_line.y_tick_interval", 0.0)))
                xlabel = task.get("xlabel", _cfg_get(cfg, "gmx_line.xlabel", "X"))
                ylabel = task.get("ylabel", _cfg_get(cfg, "gmx_line.ylabel", "Y"))
                f_w = float(task.get("fig_w", _cfg_get(cfg, "gmx_line.fig_w", 8.0)))
                f_h = float(task.get("fig_h", _cfg_get(cfg, "gmx_line.fig_h", 5.0)))
                sp_top = bool(task.get("show_top_spine", _cfg_get(cfg, "gmx_line.show_top_spine", False)))
                sp_right = bool(task.get("show_right_spine", _cfg_get(cfg, "gmx_line.show_right_spine", False)))

                # legends/colors
                legends = task.get("legends", _cfg_get(cfg, "gmx_line.legends", None))
                if isinstance(legends, str):
                    legend_list = [x.strip() for x in legends.split(";") if x.strip()]
                else:
                    legend_list = _as_list(legends)

                colors = task.get("line_colors", _cfg_get(cfg, "gmx_line.line_colors", None))
                if isinstance(colors, list):
                    color_palette = colors
                else:
                    color_palette = parse_color_input(colors) if isinstance(colors, str) else None

                if combine:
                    fig, ax = plt.subplots(figsize=(f_w, f_h))
                    for i, f in enumerate(files):
                        try:
                            df = read_xy_file(f)
                        except Exception as e:
                            st.error(f"[{tname}] Failed to read {f.name}: {e}")
                            errors += 1
                            continue
                        df["x"] = df["x"] * x_scale
                        df["y"] = df["y"] * y_scale
                        if smooth and smooth > 1:
                            df["y"] = df["y"].rolling(window=smooth, center=True).mean()

                        label = legend_list[i] if i < len(legend_list) else f.name
                        color = None
                        if color_palette and i < len(color_palette):
                            color = color_palette[i]
                        ax.plot(df["x"], df["y"], label=label, color=color, linewidth=1.5)

                    ax.set_xlabel(xlabel)
                    ax.set_ylabel(ylabel)
                    ax.legend()
                    apply_spines(ax, sp_top, sp_right)

                    if not dry_run:
                        _batch_add(fig, tname, cfg, task)
                        added += 1
                    plt.close(fig)

                else:
                    for f in files:
                        fig, ax = plt.subplots(figsize=(f_w, f_h))
                        try:
                            df = read_xy_file(f)
                            df["x"] = df["x"] * x_scale
                            df["y"] = df["y"] * y_scale
                            if smooth and smooth > 1:
                                df["y"] = df["y"].rolling(window=smooth, center=True).mean()
                            ax.plot(df["x"], df["y"], label=f.name, linewidth=1.5)
                            ax.set_xlabel(xlabel)
                            ax.set_ylabel(ylabel)
                            ax.legend()
                            apply_spines(ax, sp_top, sp_right)

                            if not dry_run:
                                base = f"{tname}_{Path(f.name).stem}"
                                _batch_add(fig, base, cfg, task)
                                added += 1
                        except Exception as e:
                            st.error(f"[{tname}] Plot failed for {f.name}: {e}")
                            errors += 1
                        finally:
                            plt.close(fig)

            elif ttype == "gmx_heatmap":
                files = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xpm",))
                if not files:
                    st.warning(f"[{tname}] No files matched.")
                    continue
                cmap = str(task.get("cmap", _cfg_get(cfg, "gmx_heatmap.cmap", "viridis")))
                f_w = float(task.get("fig_w", _cfg_get(cfg, "gmx_heatmap.fig_w", 8.0)))
                f_h = float(task.get("fig_h", _cfg_get(cfg, "gmx_heatmap.fig_h", 5.0)))
                sp_top = bool(task.get("show_top_spine", _cfg_get(cfg, "gmx_heatmap.show_top_spine", False)))
                sp_right = bool(task.get("show_right_spine", _cfg_get(cfg, "gmx_heatmap.show_right_spine", False)))

                for f in files:
                    try:
                        mat = parse_xpm(f)
                        fig, ax = plt.subplots(figsize=(f_w, f_h))
                        sns.heatmap(mat, cmap=cmap, ax=ax)
                        ax.set_title(f.name)
                        apply_spines(ax, sp_top, sp_right)
                        if not dry_run:
                            base = f"{tname}_{Path(f.name).stem}"
                            _batch_add(fig, base, cfg, task)
                            added += 1
                        plt.close(fig)
                    except Exception as e:
                        st.error(f"[{tname}] Heatmap failed for {f.name}: {e}")
                        errors += 1

            elif ttype == "gmx_fel":
                files = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xvg", ".csv", ".txt", ".dat"))
                if not files:
                    st.warning(f"[{tname}] No files matched.")
                    continue
                x_scale = float(task.get("x_scale", _cfg_get(cfg, "gmx_fel.x_scale", 1.0)))
                y_scale = float(task.get("y_scale", _cfg_get(cfg, "gmx_fel.y_scale", 1.0)))
                temp = float(task.get("temp", _cfg_get(cfg, "gmx_fel.temp", 300.0)))
                grid_n = int(task.get("grid_n", _cfg_get(cfg, "gmx_fel.grid_n", 100)))
                levels = int(task.get("levels", _cfg_get(cfg, "gmx_fel.levels", 15)))
                cmap = str(task.get("cmap", _cfg_get(cfg, "gmx_fel.cmap", "Blues_r")))
                xlabel = task.get("xlabel", _cfg_get(cfg, "gmx_fel.xlabel", "X"))
                ylabel = task.get("ylabel", _cfg_get(cfg, "gmx_fel.ylabel", "Y"))
                f_w = float(task.get("fig_w", _cfg_get(cfg, "gmx_fel.fig_w", 8.0)))
                f_h = float(task.get("fig_h", _cfg_get(cfg, "gmx_fel.fig_h", 5.0)))
                sp_top = bool(task.get("show_top_spine", _cfg_get(cfg, "gmx_fel.show_top_spine", False)))
                sp_right = bool(task.get("show_right_spine", _cfg_get(cfg, "gmx_fel.show_right_spine", False)))
                kB = 0.008314462618  # kJ/mol/K
                eps = 1e-300

                for f in files:
                    try:
                        df = read_xy_file(f)
                        if df.empty:
                            st.warning(f"[{tname}] No usable x/y in {f.name}")
                            continue
                        x = df["x"].values * x_scale
                        y = df["y"].values * y_scale

                        kde = gaussian_kde(np.vstack([x, y]))
                        xi = np.linspace(np.nanmin(x), np.nanmax(x), grid_n)
                        yi = np.linspace(np.nanmin(y), np.nanmax(y), grid_n)
                        X, Y = np.meshgrid(xi, yi)
                        zi = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)

                        zi = np.clip(zi, eps, None)
                        G = -kB * temp * np.log(zi / np.nanmax(zi))
                        G = np.where(np.isfinite(G), G, np.nan)

                        fig, ax = plt.subplots(figsize=(f_w, f_h))
                        cp = ax.contourf(X, Y, G, levels=levels, cmap=cmap)
                        plt.colorbar(cp, ax=ax, label="ΔG (kJ/mol)")
                        ax.set_xlabel(xlabel)
                        ax.set_ylabel(ylabel)
                        ax.set_title(f"FEL: {f.name}")
                        apply_spines(ax, sp_top, sp_right)

                        if not dry_run:
                            base = f"{tname}_{Path(f.name).stem}"
                            _batch_add(fig, base, cfg, task)
                            added += 1
                        plt.close(fig)

                    except Exception as e:
                        st.error(f"[{tname}] FEL failed for {f.name}: {e}")
                        errors += 1

            elif ttype == "fes_3d":
                files = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".xpm",))
                if not files:
                    st.warning(f"[{tname}] No files matched.")
                    continue
                cmap = str(task.get("cmap", _cfg_get(cfg, "fes_3d.cmap", "turbo")))
                smooth_sigma = float(task.get("smooth_sigma", _cfg_get(cfg, "fes_3d.smooth_sigma", 1.0)))
                elev = int(task.get("elev", _cfg_get(cfg, "fes_3d.elev", 45)))
                azim = int(task.get("azim", _cfg_get(cfg, "fes_3d.azim", 230)))
                show_box = bool(task.get("show_box", _cfg_get(cfg, "fes_3d.show_box", True)))
                show_floor = bool(task.get("show_floor", _cfg_get(cfg, "fes_3d.show_floor", True)))
                floor_alpha = float(task.get("floor_alpha", _cfg_get(cfg, "fes_3d.floor_alpha", 0.75)))

                x_lab = str(task.get("xlabel", _cfg_get(cfg, "fes_3d.xlabel", "PC1")))
                y_lab = str(task.get("ylabel", _cfg_get(cfg, "fes_3d.ylabel", "PC2")))
                z_lab = str(task.get("zlabel", _cfg_get(cfg, "fes_3d.zlabel", "Energy")))
                f_w = float(task.get("fig_w", _cfg_get(cfg, "fes_3d.fig_w", 10.0)))
                f_h = float(task.get("fig_h", _cfg_get(cfg, "fes_3d.fig_h", 8.0)))

                for f in files:
                    try:
                        mat = parse_xpm(f)
                        if smooth_sigma and smooth_sigma > 0:
                            mat = gaussian_filter(mat, sigma=smooth_sigma)
                        X, Y = np.meshgrid(np.linspace(0, 1, mat.shape[1]), np.linspace(0, 1, mat.shape[0]))

                        fig = plt.figure(figsize=(f_w, f_h))
                        ax = fig.add_subplot(111, projection="3d")
                        surf = ax.plot_surface(X, Y, mat, cmap=cmap, edgecolor="none", alpha=0.9)

                        zmin = float(np.nanmin(mat))
                        zmax = float(np.nanmax(mat))
                        ax.set_zlim(zmin, zmax)

                        if show_floor:
                            ax.contourf(X, Y, mat, zdir="z", offset=zmin, levels=40, cmap=cmap, alpha=floor_alpha)

                        ax.set_xlabel(x_lab)
                        ax.set_ylabel(y_lab)
                        ax.set_zlabel(z_lab)
                        ax.view_init(elev=elev, azim=azim)
                        if not show_box:
                            ax.set_axis_off()
                        fig.colorbar(surf, shrink=0.5, aspect=10)

                        if not dry_run:
                            base = f"{tname}_{Path(f.name).stem}"
                            _batch_add(fig, base, cfg, task)
                            added += 1
                        plt.close(fig)

                    except Exception as e:
                        st.error(f"[{tname}] 3D FES failed for {f.name}: {e}")
                        errors += 1

            elif ttype == "mmpbsa_decomp":
                files = _match_uploaded_files(all_files, patterns=patterns or None, exts=(".csv", ".dat", ".txt"))
                if not files:
                    st.warning(f"[{tname}] No files matched.")
                    continue

                cutoff = float(task.get("cutoff", _cfg_get(cfg, "mmpbsa_decomp.cutoff", 0.5)))
                neg_c = str(task.get("neg_c", _cfg_get(cfg, "mmpbsa_decomp.neg_c", "#8AB6C3")))
                pos_c = str(task.get("pos_c", _cfg_get(cfg, "mmpbsa_decomp.pos_c", "#DE935F")))
                lig_tags = str(task.get("ligand_tags", _cfg_get(cfg, "mmpbsa_decomp.ligand_tags", "UNK,MOL,LIG")))
                f_w = float(task.get("fig_w", _cfg_get(cfg, "mmpbsa_decomp.fig_w", 8.0)))
                f_h = float(task.get("fig_h", _cfg_get(cfg, "mmpbsa_decomp.fig_h", 5.0)))
                sp_top = bool(task.get("show_top_spine", _cfg_get(cfg, "mmpbsa_decomp.show_top_spine", False)))
                sp_right = bool(task.get("show_right_spine", _cfg_get(cfg, "mmpbsa_decomp.show_right_spine", False)))
                ylabel = str(task.get("ylabel", _cfg_get(cfg, "mmpbsa_decomp.ylabel", "ΔG (kcal/mol)")))

                tags = [t.strip() for t in lig_tags.split(",") if t.strip()]

                for f in files:
                    try:
                        df = read_table_auto(f)
                        df.columns = [str(c).strip() for c in df.columns]
                        colmap = {c.lower(): c for c in df.columns}
                        residue_col = colmap.get("residue")
                        total_col = colmap.get("total")
                        if residue_col is None or total_col is None:
                            st.error(f"[{tname}] {f.name} must contain columns 'Residue' and 'TOTAL'. Found: {list(df.columns)}")
                            errors += 1
                            continue

                        grouped = (
                            df.groupby(residue_col)
                              .agg(mean_G=(total_col, "mean"), std_G=(total_col, "std"))
                              .reset_index()
                              .rename(columns={residue_col: "Residue"})
                        )
                        grouped["std_G"] = grouped["std_G"].fillna(0.0)

                        if tags:
                            mask_lig = grouped["Residue"].apply(lambda x: any(tag in str(x) for tag in tags))
                        else:
                            mask_lig = pd.Series(False, index=grouped.index)

                        key_res = grouped[(grouped["mean_G"].abs() > cutoff) & (~mask_lig)].copy()
                        if key_res.empty:
                            st.warning(f"[{tname}] No residues pass cutoff for {f.name}.")
                            continue

                        key_res["Label"] = key_res["Residue"].apply(
                            lambda x: (str(x).split(":")[-2] + str(x).split(":")[-1]) if ":" in str(x) else str(x)
                        )
                        key_res = key_res.sort_values("mean_G").reset_index(drop=True)

                        fig, ax = plt.subplots(figsize=(f_w, f_h))
                        norm = mcolors.TwoSlopeNorm(
                            vmin=min(float(key_res["mean_G"].min()), -0.1),
                            vcenter=0,
                            vmax=max(float(key_res["mean_G"].max()), 0.1),
                        )
                        cmap = mcolors.LinearSegmentedColormap.from_list("c", [neg_c, "#FFFFFF", pos_c])
                        ax.bar(
                            key_res["Label"],
                            key_res["mean_G"],
                            yerr=key_res["std_G"],
                            color=[cmap(norm(v)) for v in key_res["mean_G"]],
                            edgecolor="black",
                            capsize=3,
                        )
                        plt.xticks(rotation=45, ha="right")
                        ax.set_ylabel(ylabel, fontweight="bold")
                        apply_spines(ax, sp_top, sp_right)

                        if not dry_run:
                            base = f"{tname}_{Path(f.name).stem}"
                            _batch_add(fig, base, cfg, task)
                            added += 1
                        plt.close(fig)

                    except Exception as e:
                        st.error(f"[{tname}] Decomp failed for {f.name}: {e}")
                        errors += 1

            else:
                st.error(f"Unknown task type: {ttype}")
                errors += 1

        if dry_run:
            st.success("Dry run completed. No plots were added to the queue.")
        else:
            st.success(f"Batch completed. Added {added} plot(s) to Export Queue. Errors: {errors}.")
            st.info("Go to '📦 Export Center' to download all plots as a ZIP.")


# ==========================================
# 6. 主程序入口
# ==========================================

def main():
    st.set_page_config(page_title="MD Toolkit Pro", layout="wide", page_icon="🧪")
    
    st.sidebar.title("📁 Global File Manager")
    uploaded_files = st.sidebar.file_uploader("Upload all MD data files", accept_multiple_files=True)
    
    
    cfg_file = st.sidebar.file_uploader('Upload plot config (.json or .yml)', type=['json','yml','yaml'], accept_multiple_files=False)
    plot_cfg = load_plot_config(cfg_file) if cfg_file else None
    st.sidebar.markdown("---")
    st.sidebar.title("🚀 Navigation")
    # 增加导出中心导航
    choice = st.sidebar.radio("Go to", [
        "MMPBSA Decomposition", 
        "GROMACS Ultimate Plotter", 
        "3D FES Visualizer",
        "🤖 Batch Auto Plot",
        "📦 Export Center"
    ])

    if choice == "📦 Export Center":
        page_export_center()
    elif choice == "🤖 Batch Auto Plot":
        # Batch requires both data and config
        page_batch_auto_plot(uploaded_files or [], plot_cfg)
        return
    elif not uploaded_files:
        st.info("👋 Welcome! Please upload your files in the **sidebar**.")
    else:
        if choice == "MMPBSA Decomposition": page_decomp(uploaded_files)
        elif choice == "GROMACS Ultimate Plotter": page_gmx(uploaded_files)
        elif choice == "3D FES Visualizer": page_3d_fes(uploaded_files)

if __name__ == "__main__":
    main()