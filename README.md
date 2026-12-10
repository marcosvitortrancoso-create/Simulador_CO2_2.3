# Simulador M1 — fluxograma com alimentação de HCl corrigida

## Conteúdo
- `app_m1.py`: interface Streamlit com quatro blocos no fluxograma. A corrente 5 entra pela esquerda; a corrente 6 entra no M1 por baixo, com seta apontada para o equipamento; a corrente 7 sai pela direita. O tanque M1 permanece ampliado e destacado.
- `modelo_m1.py`: balanços e cálculo da acidificação.
- `quimica_carbonato.py`: equilíbrio químico do sistema carbonato.
- `requirements.txt`: dependências.

## Execução
```bash
pip install -r requirements.txt
streamlit run app_m1.py
```

## Ajustes desta revisão
- Corrente 6 reposicionada diretamente abaixo do M1, com seta para cima indicando que é uma alimentação de entrada do tanque.
- Cartões dos indicadores operacionais e de recuperação reorganizados em duas colunas, com quebra de linha e fonte ajustada para evitar reticências e números cortados.
- Resíduos numéricos muito próximos de zero na vazão Q6 são normalizados para `0.0000`, evitando valores negativos artificiais como `-0.0000`.
- A interface indica `Q6 → 0` quando a demanda molar de HCl tende a zero. Para uma demanda fixa, `Q6 = ṅHCl/[HCl]`, de modo que aumentar a concentração de HCl reduz a vazão volumétrica necessária.

## Hipóteses importantes
A corrente 6 é modelada como HCl totalmente dissociado em H+ e Cl-. O pH mostrado para ela é uma estimativa ideal `−log10(CHCl)`, sem correção de atividade. A água é mostrada como solvente, mas não recebe concentração ou vazão molar calculada. A recuperação de CO2 é um limite termodinâmico, não uma previsão de desempenho real de transferência de massa.

A sintaxe dos arquivos Python foi verificada com `py_compile`; isso não substitui um teste funcional completo no Streamlit.
