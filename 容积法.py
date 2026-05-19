import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats

st.set_page_config(page_title="科学级卤水钾盐资源评估系统", layout="wide")

st.title("🌊 科学级深层卤水钾盐资源量评估平台")
st.caption("内核：储层地质映射 ➔ 蒙特卡洛随机模拟 (Monte Carlo) ➔ P90/P50/P10 概率储量评价")

tab1, tab2, tab3 = st.tabs(["1. 储层地质参数映射", "2. 蒙特卡洛容积法评估", "3. 评估报告与敏感性"])

# --- TAB 1: 储层映射 (解决参数盲猜问题) ---
with tab1:
    st.subheader("🛠️ Phase 1: 核心流体参数 (给水度 $\mu_e$) 科学映射")
    st.markdown(
        "容积法的核心痛点是给水度/有效孔隙度的确定。本模块根据储层的岩性、埋深和压实特征，自动框定流体参数的概率分布边界。")

    col1, col2 = st.columns(2)
    with col1:
        lithology = st.selectbox("主导岩相/储层类型",
                                 ["孔隙型 - 粗砂岩/砾岩", "孔隙型 - 细砂岩/粉砂岩",
                                  "裂缝-孔隙型 - 碳酸盐岩/凝灰岩 (如绿豆岩)"],
                                 index=2)
        depth = st.number_input("平均埋深 (m)", value=3500, step=100)

    with col2:
        st.markdown("**映射推理结果：**")
        # 经验/物理映射逻辑
        if "粗砂岩" in lithology:
            mu_mean, mu_std = 0.12, 0.02
        elif "细砂岩" in lithology:
            mu_mean, mu_std = 0.06, 0.015
        else:
            # 深层裂缝孔隙型储层（压实作用强，基质孔隙低，依赖裂缝发育）
            compaction_factor = max(0.5, 1.0 - (depth - 2000) * 0.0001)
            mu_mean = 0.05 * compaction_factor
            mu_std = 0.012

        st.info(
            f"🧠 系统推导：基于当前埋深与岩相压实曲线，推荐给水度 ( $\mu_e$ ) 服从正态分布：\n\n**均值: {mu_mean:.3f}，标准差: {mu_std:.3f}**")

        # 存储至 Session
        st.session_state.mu_mean = mu_mean
        st.session_state.mu_std = mu_std

# --- TAB 2: 蒙特卡洛模拟核心 ---
with tab2:
    st.subheader("🎲 Phase 2: 蒙特卡洛 (Monte Carlo) 资源量模拟")

    st.markdown("##### 📍 1. 输入体积与品位参数的不确定性")
    c1, c2, c3 = st.columns(3)
    area_mean = c1.number_input("含水层面积均值 $A$ (km²)", value=85.0)
    area_std = c1.number_input("面积标准差 (km²)", value=10.0)

    thick_mean = c2.number_input("有效厚度均值 $H$ (m)", value=18.0)
    thick_std = c2.number_input("厚度标准差 (m)", value=3.5)

    grade_mean = c3.number_input("KCl 浓度均值 $C$ (g/L)", value=22.0)
    grade_std = c3.number_input("浓度标准差 (g/L)", value=4.0)

    sim_runs = st.radio("模拟次数 (Iterations)", [1000, 5000, 10000], index=1, horizontal=True)

    if st.button("🚀 运行蒙特卡洛体积法推演", type="primary"):
        with st.spinner("正在进行多维空间随机抽样与计算..."):
            # 1. 抽取随机样本 (强制下限大于0)
            A_samples = np.maximum(np.random.normal(area_mean, area_std, sim_runs), 1.0)
            H_samples = np.maximum(np.random.normal(thick_mean, thick_std, sim_runs), 0.5)
            C_samples = np.maximum(np.random.normal(grade_mean, grade_std, sim_runs), 1.0)
            mu_samples = np.maximum(np.random.normal(st.session_state.mu_mean, st.session_state.mu_std, sim_runs),
                                    0.001)

            # 2. 核心公式计算: 资源量 Q (万吨) = [ A(km2)*1e6 * H(m) * mu * C(g/L或kg/m3) ] / 1000 / 10000
            # 简化系数: 1e6 / 1e7 = 0.1
            res_samples = A_samples * H_samples * mu_samples * C_samples * 0.1

            st.session_state.res_samples = res_samples

            # 计算 Speaman 秩相关系数 (用于绘制敏感性龙卷风图)
            df_sim = pd.DataFrame(
                {'Area': A_samples, 'Thickness': H_samples, 'SpecificYield': mu_samples, 'Grade': C_samples,
                 'Resource': res_samples})
            corrs = df_sim.corr(method='spearman')['Resource'].drop('Resource')
            st.session_state.corrs = corrs

            st.success(f"计算完成！成功生成 {sim_runs} 种地质组合可能。请前往 Tab 3 查看标准储量报告。")

# --- TAB 3: 评估报告与可视化 ---
with tab3:
    st.subheader("📊 Phase 3: SEC/JORC 级概率储量报告")
    if 'res_samples' not in st.session_state:
        st.warning("请先在 Tab 2 中运行蒙特卡洛模拟。")
    else:
        res = st.session_state.res_samples
        p90 = np.percentile(res, 10)  # P90: 有90%的概率大于该值 (探明/保守估计)
        p50 = np.percentile(res, 50)  # P50: (控制/中位估计)
        p10 = np.percentile(res, 90)  # P10: 有10%的概率大于该值 (推断/乐观估计)

        # 1. 核心数字仪表盘
        col_r1, col_r2, col_r3 = st.columns(3)
        col_r1.metric("P90 (探明储量/保守估算)", f"{p90:.2f} 万吨",
                      help="在当前地质条件下，我们有 90% 的绝对把握能开采出这个量。")
        col_r2.metric("P50 (控制储量/最可能估算)", f"{p50:.2f} 万吨", help="中值期望，也是通常对外公布的储量核心数字。")
        col_r3.metric("P10 (推断储量/乐观估算)", f"{p10:.2f} 万吨",
                      help="如果地下条件超出预期的好，最高可能达到的资源量。")

        st.markdown("---")

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            # 2. 概率密度分布图 (PDF)
            fig_dist = go.Figure()
            fig_dist.add_trace(
                go.Histogram(x=res, histnorm='probability density', name='发生概率', marker_color='#1f77b4',
                             opacity=0.7))

            # 标出 P90, P50, P10
            ymax = 1.0  # 占位
            fig_dist.add_vline(x=p90, line_dash="dash", line_color="red", annotation_text="P90 (探明)")
            fig_dist.add_vline(x=p50, line_dash="dash", line_color="green", annotation_text="P50 (控制)")
            fig_dist.add_vline(x=p10, line_dash="dash", line_color="orange", annotation_text="P10 (推断)")

            fig_dist.update_layout(title="钾盐资源量概率密度分布 (KDE)", xaxis_title="资源量 (万吨)",
                                   yaxis_title="概率密度")
            st.plotly_chart(fig_dist, use_container_width=True)

        with c_chart2:
            # 3. 敏感性龙卷风图 (Tornado Chart)
            corrs = st.session_state.corrs.sort_values(ascending=True)
            fig_tor = px.bar(x=corrs.values, y=corrs.index, orientation='h',
                             title="参数敏感性龙卷风图 (主控因素分析)",
                             labels={'x': '对最终资源量的影响权重 (Spearman相关系数)', 'y': '评估参数'})
            fig_tor.update_traces(marker_color=['#d62728' if val < 0 else '#2ca02c' for val in corrs.values])
            st.plotly_chart(fig_tor, use_container_width=True)

        st.markdown("""
        ### 👨‍🔬 算法释义与学术亮点：
        1. **摒弃确定性偏误**：深层卤水系统高度非均质，采用蒙特卡洛技术（Monte Carlo）将单点计算转换为面状概率计算，结果直接接轨国际油气与矿业 SEC/JORC 准则。
        2. **参数敏感性反演**：“龙卷风图”量化了是谁在主导您的储量变化。如果 `SpecificYield` (给水度) 的柱子最长，说明您的研究区块**最需要优先开展岩心孔渗测试**以降低投资风险。
        """)