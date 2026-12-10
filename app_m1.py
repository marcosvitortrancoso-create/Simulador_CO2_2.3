
"""Interface visual do simulador independente da unidade M1."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modelo_m1 import (
    GAS_PADRAO, descrever_corrente5, m1_acidificar,
    recuperacao_reservatorio, recuperacao_gas_finito, verificar_conservacao
)
from quimica_carbonato import alfas_de_pH, capacidade_tamponante, especiar, pK_T

st.set_page_config(page_title="M1 | Processo de acidificação", page_icon="🧪",
                   layout="wide", initial_sidebar_state="expanded")

# Identidade visual azul com M1 como equipamento central de destaque.
st.markdown("""
<style>
:root {--navy:#102f50; --blue:#1769aa; --line:#c8dced;}
.block-container {max-width:1550px; padding-top:1.25rem; padding-bottom:2.4rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#eaf4fc 0%,#f6faff 100%);}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,h1,h2,h3 {color:var(--navy);}
[data-testid="stMetric"] {background:linear-gradient(135deg,#f3f8fd,#e8f3fb);border:1px solid var(--line);border-left:4px solid #2478b9;padding:12px 14px;border-radius:11px;}
div[data-testid="stTabs"] button[aria-selected="true"] {color:var(--blue);border-bottom-color:var(--blue);}
.process-wrap {background:linear-gradient(135deg,#edf6fd,#f9fcff);border:1px solid #c7dced;border-radius:20px;padding:22px 18px;margin:10px 0 22px;box-shadow:0 8px 25px #12345a0b;}
.flow-card {background:#fff;border:1px solid #c5d9e9;border-radius:15px;padding:16px 15px;min-height:225px;box-shadow:0 4px 14px #12345a0c;}
.flow-card.feed {border-top:6px solid #1595b5;}.flow-card.product {border-top:6px solid #169477;}.flow-card.acid {border-top:6px solid #e0a13b;background:#fffaf1;}
.flow-card.main-unit {border:2px solid #1769aa;border-top:9px solid #1769aa;background:linear-gradient(145deg,#e8f4ff,#fff);min-height:285px;box-shadow:0 10px 28px #1769aa25;padding:22px 20px;}
.flow-label {display:inline-block;background:#e4f1fb;color:#14558b;border-radius:20px;padding:4px 10px;font-size:.76rem;font-weight:800;letter-spacing:.04em;margin-bottom:9px;}
.main-unit .flow-label {background:#1769aa;color:white;font-size:.82rem;padding:5px 13px;}
.flow-title {color:#12385c;font-weight:800;font-size:1.13rem;margin:2px 0 10px;}.main-unit .flow-title {font-size:1.55rem;color:#0e477a;margin:4px 0 13px;}
.flow-line {color:#405c75;font-size:.91rem;line-height:1.65;}.main-unit .flow-line {font-size:1rem;line-height:1.8;}
.species {margin-top:12px;padding-top:10px;border-top:1px solid #dce8f1;color:#49657d;font-size:.79rem;line-height:1.65;}.species b {color:#183e60;}
.flow-arrow {display:flex;align-items:center;justify-content:center;height:225px;color:#2478b9;font-size:2.5rem;font-weight:800;}
.down-arrow {text-align:center;color:#c18425;font-size:2.2rem;font-weight:900;line-height:1.0;margin:0 0 3px;}.acid-row {max-width:510px;margin:12px auto 0;}
.inlet-arrow {display:flex;align-items:center;justify-content:center;gap:10px;color:#a66b13;font-size:.9rem;font-weight:800;letter-spacing:.04em;margin:5px 0 8px;}.inlet-arrow .shaft {font-size:2.4rem;line-height:.8;color:#d18a21;}
.kpi-grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:8px 0 16px;}
.kpi-card {min-width:0;max-width:100%;overflow:hidden;background:linear-gradient(135deg,#f3f8fd,#e8f3fb);border:1px solid #c8dced;border-left:4px solid #2478b9;padding:14px 16px;border-radius:11px;}
.kpi-label {font-size:.78rem;color:#49657d;font-weight:700;margin-bottom:5px;}
.kpi-value {font-size:clamp(1rem,1.2vw,1.25rem);font-weight:800;color:#12385c;line-height:1.3;overflow-wrap:anywhere;word-break:normal;white-space:normal;font-variant-numeric:tabular-nums;}
.kpi-help {font-size:.72rem;color:#627b91;margin-top:4px;}
@media(max-width:600px){.kpi-grid{grid-template-columns:minmax(0,1fr);}}
.note {background:#edf6fc;border-left:4px solid #2478b9;padding:10px 13px;border-radius:7px;color:#29465f;}.section-kicker {color:#2478b9;font-weight:800;text-transform:uppercase;letter-spacing:.07em;font-size:.75rem;}
div[data-testid="stDataFrame"] {border:1px solid #d5e3ef;border-radius:9px;}
</style>
""", unsafe_allow_html=True)

st.title("M1 | Tanque de acidificação")
st.markdown(
    '<div class="note">Modelo independente: a corrente 5 é alimentada manualmente com os resultados de C1. '
    'O simulador calcula a adição de HCl, a corrente 7 e o limite termodinâmico de recuperação de CO₂.</div>',
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("Parâmetros do processo")
    with st.expander("01 · Alimentação — corrente 5", expanded=True):
        pH5_in=st.number_input("pH₅ informado",0.0,14.0,10.0,0.1)
        CT5=st.number_input("CT₅ (mol/m³)",0.0,value=100.0,step=5.0)
        Q5_Lh=st.number_input("Vazão Q₅ (L/h)",0.001,value=280.0,step=10.0)
        usar_na=st.checkbox("Informar [Na⁺]₅",False)
        Na5_input=st.number_input("[Na⁺]₅ (mol/L)",0.0,value=0.1,step=0.01,format="%.5f") if usar_na else None
        if not usar_na: st.caption("Na⁺ inferido pelo balanço de carga.")
    with st.expander("02 · Acidificação — corrente 6", expanded=True):
        T_C=st.number_input("Temperatura (°C)",0.0,60.0,25.0,1.0)
        alvo=st.slider("Meta mínima α₀ na corrente 7",0.90,0.999,0.99,0.001,format="%.3f")
        c_HCl=st.number_input("Concentração HCl (mol/L)",0.001,12.0,1.0,0.1)
        atividade=st.toggle("Coeficientes de atividade (Davies)",False)
    with st.expander("03 · Contato líquido–gás", expanded=True):
        gas_nome=st.selectbox("Composição do gás",list(GAS_PADRAO)+["Personalizado"])
        y_gas=st.number_input("Fração molar de CO₂",0.0,1.0,0.01,0.001,format="%.6f") if gas_nome=="Personalizado" else GAS_PADRAO[gas_nome]
        P_atm=st.number_input("Pressão total (atm)",0.001,100.0,1.0,0.1)
        tipo_gas=st.radio("Modelo de fase gasosa",["Reservatório infinito","Vazão de gás finita"])
        G_gas=st.number_input("Vazão de gás (mmol/s)",0.000001,value=1.0,step=0.1)*1e-3 if tipo_gas=="Vazão de gás finita" else None

Q5_m3s=Q5_Lh/3.6e6
try:
    s5_est=descrever_corrente5(pH5_in,CT5,Q5_m3s,T_C,atividade,None)
    Na5=float(Na5_input) if Na5_input is not None else float(s5_est["Na_molL"])
    if Na5 < 0: raise ValueError("A combinação de pH₅ e CT₅ implica [Na⁺] negativa.")
    s5=especiar(Na5,0.0,CT5/1000.0,T_C,atividade)
    m1=m1_acidificar(pH5_in,CT5,Q5_m3s,alvo,c_HCl,T_C,atividade,na5_molL=Na5)
    rec=(recuperacao_reservatorio(m1,y_gas,P_atm,T_C,atividade) if tipo_gas=="Reservatório infinito"
         else recuperacao_gas_finito(m1,G_gas,y_gas,P_atm,T_C,atividade))
    conserv=verificar_conservacao(m1,rec if tipo_gas=="Vazão de gás finita" else None)
except Exception as exc:
    st.error(f"Não foi possível calcular este cenário: {exc}")
    st.stop()

pH5=float(s5["pH"])
if Na5_input is not None and abs(pH5-pH5_in)>0.05:
    st.warning(f"Os dados de entrada não são simultaneamente compatíveis: pH recalculado = {pH5:.3f}, enquanto o valor digitado foi {pH5_in:.3f}. O cálculo usa [Na⁺] informada e pH obtido por eletroneutralidade.")
if atividade and m1["forca_ionica_M"]>0.5:
    st.warning("Força iônica acima da faixa usual de aplicação da equação de Davies.")
if not atividade and m1["forca_ionica_M"]>0.05:
    st.info("A solução pode apresentar não idealidade relevante. Considere comparar com a opção Davies.")
if m1["ja_acido"]:
    st.success("A corrente 5 já atende à meta de α₀; a demanda calculada de HCl é zero.")

# Inventário de espécies: H2CO3* é o conjunto CO2(aq)+H2CO3 na convenção do modelo.
def species_rows(state, Q_Lh, stream, acid_feed=False):
    Q_Ls=Q_Lh/3600.0
    if acid_feed:
        # HCl é tratado como eletrólito forte totalmente dissociado.
        species=[("H⁺","Cátion ácido",c_HCl,"Íon proveniente da dissociação de HCl"),
                 ("Cl⁻","Ânion acompanhante",c_HCl,"Íon proveniente da dissociação de HCl"),
                 ("H₂O","Solvente","—","Solvente; não contabilizado no balanço de espécies dissolvidas")]
    else:
        ct=state["ct"]
        species=[
            ("H₂CO₃*","Carbono neutro",state["CO2aq"],"CO₂(aq) + H₂CO₃ na convenção do modelo"),
            ("HCO₃⁻","Ânion carbonato",state["HCO3"],"Bicarbonato"),
            ("CO₃²⁻","Ânion carbonato",state["CO3"],"Carbonato"),
            ("Na⁺","Cátion forte",state["na"],"Sódio"),
            ("Cl⁻","Ânion forte",state["cl"],"Cloreto"),
            ("H⁺","Cátion ácido",state["H"],"Hidrogênio livre no equilíbrio"),
            ("OH⁻","Ânion básico",state["OH"],"Hidróxido"),
            ("H₂O","Solvente","—","Solvente; não contabilizado no balanço de espécies dissolvidas"),
        ]
    rows=[]
    for name,kind,c,desc in species:
        if c=="—":
            rows.append({"Espécie":name,"Classe":kind,"Concentração (mol/L)": "—",
                         "Vazão molar (mol/s)":"—","Observação":desc})
        else:
            # Remove apenas resíduos numéricos próximos de zero (inclusive -0.0000).
            c_num=float(c)
            if abs(c_num) < 5e-8:
                c_num=0.0
            n_num=c_num*Q_Ls
            if abs(n_num) < 5e-12:
                n_num=0.0
            rows.append({"Espécie":name,"Classe":kind,"Concentração (mol/L)":c_num,
                         "Vazão molar (mol/s)":n_num,"Observação":desc})
    return pd.DataFrame(rows)

# State 7 and stream 6 inventories. 6 is ideal fully dissociated HCl solution.
state7=especiar(m1["Na7_molL"],m1["Cl7_molL"],m1["CT7_molm3"]/1000.0,T_C,atividade)
t5=species_rows(s5,Q5_Lh,"5")
# Remove round-off residue from the calculated acid-feed flow before displaying its inventory.
Q6_display = float(m1["Q6_L_h"])
if abs(Q6_display) < 1e-8:
    Q6_display = 0.0
t6=species_rows({},Q6_display,"6",True)
t7=species_rows(state7,m1["Q7_L_h"],"7")

# --------------------------- process flow diagram ---------------------------
# Quatro blocos: correntes 5, 6, 7 e equipamento M1.
st.markdown('<div class="section-kicker">Fluxograma da unidade · visão geral das correntes</div>',unsafe_allow_html=True)
sp5="H₂CO₃* · HCO₃⁻ · CO₃²⁻<br>Na⁺ · H⁺ · OH⁻"
sp6="H⁺ · Cl⁻<br>H₂O (solvente)"
sp7="H₂CO₃* · HCO₃⁻ · CO₃²⁻<br>Na⁺ · Cl⁻ · H⁺ · OH⁻"
st.markdown('<div class="process-wrap">',unsafe_allow_html=True)
f5,farr1,fm1,farr2,f7=st.columns([1.25,.28,2.0,.28,1.25],gap="small")
with f5:
    st.markdown(f'''<div class="flow-card feed">
      <div class="flow-label">CORRENTE 5 · ENTRADA</div><div class="flow-title">Alimentação líquida</div>
      <div class="flow-line"><b>pH:</b> {pH5:.3f}<br><b>Vazão:</b> {Q5_Lh:.3g} L/h<br><b>CT:</b> {CT5:.3g} mol/m³</div>
      <div class="species"><b>Espécies:</b><br>{sp5}</div></div>''',unsafe_allow_html=True)
with farr1: st.markdown('<div class="flow-arrow">➜</div>',unsafe_allow_html=True)
with fm1:
    st.markdown(f'''<div class="flow-card main-unit">
      <div class="flow-label">EQUIPAMENTO CENTRAL</div><div class="flow-title">M1 · Tanque de acidificação</div>
      <div class="flow-line"><b>Operação:</b> neutralização parcial com HCl<br><b>HCl requerido:</b> {m1['nHCl_mol_s']:.4g} mol/s<br>
      <b>Especificação de saída:</b> α₀₇ = {m1['alfa0_7']:.2%}<br><b>pH de saída:</b> {m1['pH7']:.3f}<br><b>Vazão de saída:</b> {m1['Q7_L_h']:.3g} L/h</div>
      <div class="species"><b>Função:</b> receber as correntes 5 e 6, promover a acidificação e gerar a corrente 7.</div></div>''',unsafe_allow_html=True)
with farr2: st.markdown('<div class="flow-arrow">➜</div>',unsafe_allow_html=True)
with f7:
    st.markdown(f'''<div class="flow-card product">
      <div class="flow-label">CORRENTE 7 · SAÍDA</div><div class="flow-title">Líquido acidificado</div>
      <div class="flow-line"><b>pH:</b> {m1['pH7']:.3f}<br><b>Vazão:</b> {m1['Q7_L_h']:.3g} L/h<br><b>CT:</b> {m1['CT7_molm3']:.3g} mol/m³</div>
      <div class="species"><b>Espécies:</b><br>{sp7}</div></div>''',unsafe_allow_html=True)
# A corrente 6 fica alinhada exatamente abaixo do equipamento: a seta sobe e entra no M1.
_, _, acid_col, _, _ = st.columns([1.25,.28,2.0,.28,1.25], gap="small")
with acid_col:
    st.markdown('<div class="inlet-arrow"><span class="shaft">↑</span><span>ALIMENTAÇÃO LATERAL · CORRENTE 6 ENTRA NO M1</span></div>',unsafe_allow_html=True)
    pH6_ideal=-np.log10(c_HCl)
    st.markdown(f'''<div class="flow-card acid"><div class="flow-label">CORRENTE 6 · ENTRADA NO M1</div>
      <div class="flow-title">Solução de HCl</div><div class="flow-line"><b>pH ideal estimado:</b> {pH6_ideal:.3f}<br>
      <b>Vazão:</b> {Q6_display:.4g} L/h<br><b>Concentração de HCl:</b> {c_HCl:.4g} mol/L</div>
      <div class="species"><b>Espécies:</b><br>{sp6}<br><span style="font-size:.74rem">HCl totalmente dissociado no modelo. Para demanda molar fixa, maior [HCl] reduz Q₆; quando a demanda de HCl tende a zero, Q₆ → 0.</span></div></div>''',unsafe_allow_html=True)
st.markdown('</div>',unsafe_allow_html=True)

def render_kpis(items):
    cards=[]
    for label,value,help_text in items:
        cards.append(f'<div class="kpi-card"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-help">{help_text}</div></div>')
    st.markdown('<div class="kpi-grid">'+''.join(cards)+'</div>',unsafe_allow_html=True)

tab1,tab2,tab3,tab4=st.tabs(["Painel do processo","Inventário químico das correntes","Recuperação de CO₂","Balanços e premissas"])
with tab1:
    st.subheader("Indicadores operacionais")
    render_kpis([
        ("pH₅",f"{pH5:.3f}","Alimentação"),
        ("pH₇",f"{m1['pH7']:.3f}","Saída acidificada"),
        ("HCl requerido",f"{m1['nHCl_mol_s']:.4g} mol/s","Demanda molar"),
        ("Recuperação de equilíbrio",f"{rec['recuperacao_pct']:.2f}%","Limite termodinâmico"),
    ])
    render_kpis([
        ("Vazão Q₅",f"{Q5_Lh:.4g} L/h","Corrente de alimentação"),
        ("Vazão Q₆",f"{Q6_display:.4g} L/h","Solução de HCl"),
        ("Vazão Q₇",f"{m1['Q7_L_h']:.4g} L/h","Corrente de saída"),
        ("Diluição Q₆/Q₅",f"{m1['diluicao_pct']:.3f}%","Aumento relativo de volume"),
    ])
    st.subheader("Especificação de acidificação")
    st.markdown(f'<div class="note">Meta definida: α₀₇ ≥ <b>{alvo:.3%}</b> · Resultado: α₀₇ = <b>{m1["alfa0_7"]:.3%}</b> · pH₇ = <b>{m1["pH7"]:.4f}</b>.</div>',unsafe_allow_html=True)
    st.caption("A demanda de HCl é calculada como a menor adição que satisfaz a especificação, incluindo a diluição da corrente 7.")

with tab2:
    st.subheader("Espécies químicas por corrente")
    st.markdown("As tabelas incluem as espécies dissolvidas explicitamente representadas ou consideradas na formulação do modelo. A água aparece como solvente, sem vazão molar calculada. pH e vazão volumétrica de cada corrente também são apresentados nos cabeçalhos.")
    c5,c6,c7=st.columns(3)
    with c5:
        st.markdown("**Corrente 5 · alimentação de C1**")
        st.metric("pH₅",f"{pH5:.3f}")
        st.dataframe(t5,hide_index=True,use_container_width=True)
    with c6:
        st.markdown("**Corrente 6 · solução de HCl**")
        st.metric("pH₆ ideal estimado",f"{pH6_ideal:.3f}")
        st.metric("Vazão volumétrica Q₆",f"{Q6_display:.4g} L/h")
        st.caption(f"Q₆ → 0 quando a demanda molar de HCl → 0. Para demanda fixa, Q₆ = ṅHCl/[HCl]; portanto, aumentar [HCl] reduz a vazão necessária.")
        st.dataframe(t6,hide_index=True,use_container_width=True)
    with c7:
        st.markdown("**Corrente 7 · saída de M1**")
        st.metric("pH₇",f"{m1['pH7']:.3f}")
        st.dataframe(t7,hide_index=True,use_container_width=True)
    st.info("Hipótese da corrente 6: HCl é considerado eletrólito forte, totalmente dissociado em H⁺ e Cl⁻. HCl molecular, pares iônicos e espécies de impurezas não são calculados. Na corrente 5, o modelo considera Na⁺, sistema carbonato, H⁺ e OH⁻; outros sais não estão incluídos.")
    csv=pd.concat([t5.assign(Corrente="5"),t6.assign(Corrente="6"),t7.assign(Corrente="7")],ignore_index=True)
    st.download_button("Exportar inventário químico (CSV)",csv.to_csv(index=False).encode("utf-8-sig"),
                       "inventario_especies_M1.csv","text/csv",type="primary")

with tab3:
    st.subheader("Limite termodinâmico de recuperação")
    render_kpis([
        ("CO₂ potencialmente liberável",f"{rec['liberavel_mol_s']:.5g} mol/s","Estimativa no equilíbrio"),
        ("CO₂ remanescente no líquido",f"{rec['remanescente_mol_s']:.5g} mol/s","Após contato com a fase gasosa"),
        ("pH após equilíbrio",f"{rec['pH_eq']:.4f}" if np.isfinite(rec["pH_eq"]) else "—","Estado final calculado"),
    ])
    if tipo_gas=="Reservatório infinito":
        st.write(f"Pressão parcial de CO₂ no gás: **{y_gas*P_atm:.5g} atm** · pressão parcial de equilíbrio inicial: **{rec['P_eq_atm']:.5g} atm**.")
    else:
        k=st.columns(2)
        k[0].metric("yCO₂ na saída do gás",f"{rec['y_gas_saida']:.5g}")
        k[1].metric("Vazão total de gás na saída",f"{rec['G_gas_saida_mol_s']:.5g} mol/s")
    st.warning("A recuperação calculada é um limite de equilíbrio. Não equivale à recuperação real do equipamento, pois não há modelo de cinética, transferência de massa, área interfacial, agitação ou tempo de residência.")
    pk1,pk2,pkw=pK_T(T_C)
    ph=np.linspace(0,14,400)
    I=m1["forca_ionica_M"] if atividade else 0.0
    a0,a1,a2=alfas_de_pH(ph,T_C,I,atividade)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=ph,y=a0,name="H₂CO₃*",line=dict(color="#1769aa",width=3)))
    fig.add_trace(go.Scatter(x=ph,y=a1,name="HCO₃⁻",line=dict(color="#16a6a1",width=3)))
    fig.add_trace(go.Scatter(x=ph,y=a2,name="CO₃²⁻",line=dict(color="#e39a36",width=3)))
    fig.add_vline(x=pH5,line_dash="dot",line_color="#536b83",annotation_text="pH₅")
    fig.add_vline(x=m1["pH7"],line_dash="dash",line_color="#12345a",annotation_text="pH₇")
    fig.add_hline(y=alvo,line_dash="dash",line_color="#16856c",annotation_text="Meta α₀")
    fig.update_layout(height=410,xaxis_title="pH",yaxis_title="Fração do carbono inorgânico total",
                      yaxis_range=[0,1],legend_title="Espécies",plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fig,use_container_width=True)
    beta=capacidade_tamponante(ph,CT5/1000,T_C,I,atividade)*1000
    fb=go.Figure(go.Scatter(x=ph,y=beta,name="β",line=dict(color="#2478b9",width=3)))
    fb.add_vline(x=pH5,line_dash="dot",annotation_text="pH₅")
    fb.add_vline(x=m1["pH7"],line_dash="dash",annotation_text="pH₇")
    fb.update_layout(height=300,xaxis_title="pH",yaxis_title="β (mol/m³ por unidade de pH)",
                     yaxis_type="log",plot_bgcolor="white",paper_bgcolor="white")
    st.plotly_chart(fb,use_container_width=True)
    st.caption(f"Constantes calculadas para {T_C:.1f} °C: pK₁ = {pk1:.3f}; pK₂ = {pk2:.3f}; pKᵥ = {pkw:.3f}.")

with tab4:
    st.subheader("Fechamento dos balanços")
    df=pd.DataFrame([{"Verificação":k,"Resíduo":v} for k,v in conserv.items()])
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.subheader("Hipóteses e fronteiras do modelo")
    st.markdown("""
- A corrente 5 é uma condição de contorno fornecida pelo usuário; C1 não é simulada.
- M1 é tratado como misturador fechado e isotérmico, com volumes aditivos.
- O equilíbrio ácido–base é considerado instantâneo.
- Os íons fortes contemplados são Na⁺ e Cl⁻; outros sais, impurezas e contraíons não estão incluídos.
- O sistema carbonato é representado por H₂CO₃*/HCO₃⁻/CO₃²⁻.
- HCl é considerado totalmente dissociado; a corrente 6 não contém carbono no modelo.
- A lei de Henry é aplicada ao CO₂ molecular dissolvido conforme a aproximação implementada no módulo químico.
- Davies é uma aproximação e deve ser utilizada dentro de sua faixa de validade.
- A recuperação é termodinâmica, não uma previsão de desempenho real do equipamento.
    """)
    st.info("As correlações e constantes estão documentadas em quimica_carbonato.py. O próprio módulo recomenda conferência das fontes bibliográficas antes de publicação.")

st.divider()
st.caption("M1 · Modelo de balanços e equilíbrio químico · Resultados condicionados às hipóteses e aos dados de entrada.")
