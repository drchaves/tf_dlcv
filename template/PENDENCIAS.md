# Pendências — `paper_ieee.tex`

## Urgente: textos com números antigos (época 12 do Rain100L)

- [x] **Resumo.** *Resolvido: segunda metade reescrita com a época 20 e o achado sobre as métricas, sem latência.* Dizia "No regime de chuva leve (Rain100L), a variante híbrida com peso 0,10 superou o baseline nas três métricas (27,32 dB contra 27,10 dB em PSNR)". Esses são os números da época 12. Na época 20: Híbrida 0,10 = 26,06 dB × MSLKAD original 25,91 dB, com o melhor PSNR e o melhor LPIPS. O melhor SSIM é o da MS-SSIM 0,05 (0,8647 × 0,8646).
- [x] **Introdução, item 3 das contribuições.** *Resolvido: "as variantes ficam muito próximas, e a combinação híbrida com λ = 0,10 obtém o melhor PSNR(Y) e o melhor LPIPS".* "Em chuva leve, a combinação híbrida com λ = 0,10 obtém os melhores resultados nas três métricas." Deixou de valer para o SSIM, que tem diferença de 0,0001.

## Precisão técnica

- [ ] **"Pirâmide Laplaciana" na Introdução.** O 2º parágrafo diz "penalidade de Charbonnier sobre uma pirâmide Laplaciana". O `EdgeLoss` do MSLKAD (`MSLKAD/loss/loss.py:64-89`) usa só o **primeiro nível** da pirâmide. *Decisão: manter por enquanto.*
- [x] **Descrição do termo Laplaciano na Seção II.** *Resolvido: "primeiro nível da pirâmide Laplaciana", com as etapas descritas.*
- [ ] **Citação [12] na Introdução.** Blau e Michaeli (*perception-distortion tradeoff*) está presa à frase "Três aspectos dessa função objetivo motivam este trabalho" e não sustenta diretamente os três aspectos listados. Avaliar se muda de lugar ou sai.
- [ ] **Origem dos dados de treino.** O rascunho original dizia "640 pares de treino do Rain13K", mas `scripts/run_rain100h.sh` lê `datasets/Rain100H/train`. Nada no código, nos checkpoints ou no CSV confirma o Rain13K. Hoje o artigo diz só "640 pares de treino por conjunto". *Usuário não sabe; manter sem afirmar a origem.*

## Siglas e notação

- [ ] **Siglas sem nome completo na Introdução.** O template exige definir cada sigla na primeira vez que aparece no texto, mesmo que já esteja no resumo. Na Introdução, MSLKAD, MSE, MS-SSIM e LPIPS aparecem sem o nome completo.
- [ ] **Parâmetros: 9,30 M (Introdução) × 9,31 M (artigo do MSLKAD, Tabela 4).** Conferir a nossa contagem.
- [x] **Notação a definir no primeiro uso.** *Resolvido.*
- [ ] **Y com dois significados.** Y é a imagem limpa e também o canal de luminância ("PSNR(Y)"). Avaliar se vale trocar um dos dois.
- [x] **Notação da perda base (𝓛_VGG, 𝓛_Lap).** *Resolvido: agora é 𝓛_PL e 𝓛_EDGE em todo o artigo.*

## Artigo do MSLKAD × nosso trabalho

Fonte: `Multi-Scale_Large_Kernel_Attention_for_Single-Image_Deraining.pdf` (raiz do repositório).

- [x] **Seleção do modelo pelo conjunto de teste.** *Resolvido: os checkpoints confirmaram o `best` na época 20 no Rain100H e na época 12 no Rain100L. O artigo reporta a última época nos dois conjuntos (`results/rain100l_epoch20.tsv`, gerado por `scripts/eval_checkpoints.py`; `plot_results.py --override-tsv`). A IV-B discute a divergência entre as métricas. A III-B e a Tabela I foram atualizadas.*
- [x] **Circularidade do LPIPS.** *Resolvido: está na IV-B, com os dados dos dois conjuntos.*
- [ ] **LPIPS como métrica é acréscimo nosso.** O artigo do MSLKAD reporta só PSNR e SSIM no canal Y. A Tabela I mostra isso, mas o texto não diz explicitamente.
- [ ] **Datasets diferentes do artigo.** O artigo do MSLKAD usa Rain200L/H, e nós usamos Rain100L/H. A Tabela I mostra isso, e a IV-B compara 18,7 dB com 33,09 dB (Rain200H) com cautela. Conferir se ainda resta "protocolo oficial" ambíguo no texto.
- [x] **Semente única.** *Resolvido: parágrafo na IV-B.*
- [x] **Treino curto.** *Resolvido: parágrafo na IV-B.*
- [ ] **Latência 4× maior que a do artigo.** O artigo informa 68,4 ms, e nós medimos 292 ms (256×256). O texto atual não compara. Investigar só se for necessário.

## Seção IV

- [x] **Subseção única.** *Resolvido: "A. Resultados" e "B. Limitações das Métricas".*
- [ ] **Dados que saíram com a IV-A.** "9,30 M parâmetros e 601,74 GMACs em 256×256". Avaliar se entram (ver a divergência 9,30 × 9,31 M). Atenção ao limite de páginas.
- [ ] **Fig. 1 (comparação visual).** Os rótulos dentro da imagem ("Baseline (ICIP'26)", "+Sobel (λ=0.05)", "Ground Truth (HR)") usam ponto decimal e outra fonte. Regenerar com `plot_results.py` (`generate_qualitative_comparison_figure`), usando os checkpoints da **época 20** (`*_last.pt`), a fonte do artigo (STIX) e os nomes do texto. Checkpoints: `checkpoints/checkpoints/`. Teste: `test-20261129T182241Z-1-001/test/Rain100H`.
- [x] **Fig. 2.** *Resolvida: fonte no estilo Times (STIX), "MSLKAD original", vírgula decimal, Rain100L da época 20, tamanho exato da coluna.*
- [x] **Tabela II.** *Resolvida: nomes do texto, legenda com época e latência, Rain100L da época 20.*

## Resumo

- [x] *Resolvido: a menção à latência saiu do resumo.* O resumo terminava com "sem alterar a latência de inferência, de cerca de 292 ms". Rever a ênfase em latência, que fica constante por construção. Rever junto com o item urgente acima.

## Limite de páginas

- 4 páginas de conteúdo + 5ª só com referências. **Hoje o artigo está no limite**: a Conclusão termina na página 4. Qualquer acréscimo exige corte.
