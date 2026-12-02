# Habitat Ising v2.2.0

Formulação QUBO–Ising corrigida para o Desafio 4 — proteção de habitats em Roraima. **O objetivo é minimizar custo e maximizar conectividade local; as quatro áreas mínimas por habitat são restrições duras.** A partir desta versão, o QUBO padrão usa **folga linear do déficit quantizado**, eliminando os acoplamentos quadráticos densos entre células do mesmo habitat. A codificação quadrática anterior continua disponível como `squared_slack` para comparação. Os dados `small`, `medium` e `large` acompanham o pacote. A antiga formulação de metas suaves permanece disponível somente como `soft_habitat_legacy` e seus resultados não devem ser misturados aos desta versão.

**Idiomas / Languages / Idiomas:** [Português](#português) · [English](#english) · [Español](#español)

## Português

### 1. O que mudou conceitualmente

Na versão corrigida, uma variável binária `x_i` decide se a célula livre `i` será protegida. Células já protegidas entram como constantes da paisagem; células excluídas não entram no modelo.

- **Objetivo:** custo total das novas células menos conectividade local.
- **Restrições:** área mínima de cada um dos quatro habitats, disponibilidade e binariedade.
- **Codificação padrão:** `linear_slack`, com folga inteira não negativa representando o déficit quantizado.
- **Codificação de comparação:** `squared_slack`, que preserva a penalidade quadrática da v2.1.0.
- **Orçamento antigo:** opcional, com `--enforce-budget`; não é escondido nem relaxado quando ativado.
- **Modo legado:** `--formulation soft_habitat_legacy` reproduz a formulação anterior, na qual cobertura era objetivo suave e orçamento era obrigatório.

Não há alegação de vantagem quântica. A conectividade usada é local e não certifica componente único, corredor ecológico ou qualidade biológica. Custos são proxies. Em quantum annealing, as restrições são representadas por penalidades; portanto, toda leitura precisa passar pela auditoria antes de ser chamada de solução.

### 2. Formulação corrigida

O objetivo escalar é:

```text
F(x) = eta * (Σ_i c_i x_i) / C_escala − beta_E S_E(x) − beta_A S_A(x)
S_E = Σ_(i,j)∈E x_i x_j
S_A = Σ_i p_i x_i
K_loc = (S_E + S_A) / (|E| + Σ_i p_i)
```

Por padrão, `eta=cost_weight=1`, `C_escala=cost_scale=Σ_i c_i`, `lambda=0,5` e `beta_E=beta_A=lambda/(|E|+Σ_i p_i)`. Assim, com os padrões, `F=custo_normalizado−lambda*K_loc`. Se `beta_E` ou `beta_A` forem personalizados, a auditoria segue exatamente esses coeficientes. `lambda=0` produz a versão somente custo.

As metas originais são:

```text
A_h + Σ_i a_ih x_i >= T_h,  para todo habitat h
x_i ∈ {0,1}
```

Para representá-las no QUBO sem desigualdades soltas, usa-se quantização conservadora de área com `area_delta=Δa=0,01 ha`:

```text
w_ih = floor(a_ih / Δa)
Rint_h = ceil((T_h − A_h) / Δa)
Σ_i w_ih x_i >= Rint_h
```

Na codificação padrão `linear_slack`, introduz-se uma folga inteira não negativa `d_h`:

```text
Σ_i w_ih x_i + d_h >= Rint_h
H = F + Σ_h P_H,h d_h
```

Como `P_H,h>0`, o mínimo para um `x` fixo ocorre em `d_h=max(0,Rint_h−Σ_i w_ih*x_i)`. Assim, a penalidade efetiva é proporcional ao déficit quantizado, sem criar termos `x_i x_j` entre todas as células do mesmo habitat. O modo `squared_slack` preserva a formulação anterior:

```text
s_h = Σ_i w_ih x_i − Rint_h >= 0
g_h = Σ_i w_ih x_i − Rint_h − s_h = 0
H = F + Σ_h P_H,h g_h²
```

O orçamento antigo, quando ativado, segue o mesmo princípio: folga linear de excedente no modo `linear_slack` e igualdade quadrática no modo `squared_slack`. Por padrão, `P_H` e `P_B` recebem uma cota heurística de dominância baseada na amplitude do objetivo; com os pesos padrão, ambos valem `2,5`. Isso não dispensa a verificação exata das restrições.

Recursos lógicos sem orçamento, com `Δa=0,01 ha`:

| Instância | Codificação | Variáveis QUBO | Acoplamentos | Bits de folga por habitat |
|---|---|---:|---:|---|
| small | `linear_slack` | 84 | 23 | 20, 16, 16, 20 |
| small | `squared_slack` | 83 | 1.455 | 20, 16, 15, 20 |
| medium | `linear_slack` | 93 | 40 | 21, 15, 16, 21 |
| medium | `squared_slack` | 95 | 2.159 | 21, 17, 16, 21 |
| large | `linear_slack` | 284 | 512 | 24, 19, 19, 22 |
| large | `squared_slack` | 292 | 35.055 | 26, 21, 21, 24 |

Qubits **físicos** medidos no embedding em topologia **Pegasus-16 representativa** (offline, sem credenciais; nenhuma amostra submetida):

| Instância | Codificação | Qubits físicos | Cadeia média |
|---|---|---:|---:|
| small | `linear_slack` | 85 | 1,01 |
| small | `squared_slack` | 467 | 5,63 |
| medium | `linear_slack` | 97 | 1,04 |
| medium | `squared_slack` | 698 | 7,35 |
| large | `linear_slack` | 380 | 1,34 |
| large | `squared_slack` | não embarcou (timeout 240 s) | — |

Ou seja, a codificação linear reduz os qubits físicos em ~5,5× (small) e ~7× (medium) e torna o caso large embarcável com cadeias curtas. Na QPU real os números mudam conforme a topologia; use `examples/estimate_qubits.py --instance all --compare-encodings --target qpu`.

A convenção QUBO é `xᵀQx`, com um coeficiente por par `i<j`. Em Ising, `x=(1+s)/2`, `h_i=q_i/2+Σ_j Q_ij/4` e `J_ij=Q_ij/4`. O pacote verifica numericamente QUBO = Ising = Hamiltonian.

### 3. Solvers e certificados

O mesmo QUBO/BQM pode ser usado por **SA clássico**, **busca tabu**, **descida local**, **quantum annealing com minor embedding** e **Leap Hybrid BQM**. O **CP-SAT** é um baseline independente: impõe diretamente as desigualdades quantizadas no modo `linear_slack` (ou as igualdades da v2.1.0 no modo `squared_slack`), inclui orçamento somente quando ativado e lineariza apenas os produtos das arestas de conectividade:

```text
z_ij <= x_i;  z_ij <= x_j;  z_ij >= x_i + x_j − 1
```

Como as igualdades duras anulam `g_h` e `u_Δ` no subespaço admitido, essas penalidades não entram no objetivo CP-SAT. Os coeficientes reais são escalados para inteiros, por padrão por `10^12`; anular coeficiente não nulo ou exceder int64 provoca erro explícito. `OPTIMAL` refere-se ao objetivo inteiro escalado. `FEASIBLE` sob limite de tempo não prova otimalidade, `INFEASIBLE` é um certificado estruturado e `UNKNOWN` não é apresentado como prova de inviabilidade.

### 4. Instalação e início

Python 3.10 ou superior. Formulação e SA local não exigem bibliotecas externas:

```bash
cd habitat_ising
python run.py --instance facil --solver sa --num-reads 1000 --seco
python run.py --instance facil --solver sa --num-reads 1000 --seeds 42 43 44
python run.py --instance medio --solver sa,tabu,local --num-reads 1000
```

Para CP-SAT:

```bash
python -m pip install -r requirements-cpsat.txt
python run.py --instance facil,medio --solver cpsat --cpsat-time-limit 60 --cpsat-workers 1
python run.py --instance medio --solver classical_all --num-reads 1000 --cpsat-time-limit 60
```

Para QPU, híbrido ou SA Ocean:

```bash
python -m pip install -r requirements.txt
# Configure DWAVE_API_TOKEN e o perfil D-Wave fora do código.
python run.py --instance medio --solver qa --num-reads 1000 --batch-size 500 --seco
# Somente depois de revisar o plano e autorizar o consumo:
python run.py --instance medio --solver qa --num-reads 1000 --batch-size 500
python run.py --instance dificil --solver hibrido --hybrid-time-limit 20 --seco
```

`--seco` não cria cliente ou sampler, não procura embedding, não grava resultados e não submete trabalho. `all` combina três instâncias e seis solvers; `classical_all` executa SA, tabu, local e CP-SAT. CP-SAT e híbrido fazem uma chamada por semente e ignoram `num_reads`.

Para reproduzir o modo antigo, deixe isso explícito:

```bash
python run.py --instance facil --solver sa --formulation soft_habitat_legacy --alpha 1 1 1 1
```

`alpha` pertence somente ao legado e é rejeitado na formulação corrigida.

### 5. Notebook e função pública

Abra `examples/habitat_ising_trilingue.ipynb` ou use:

```python
from habitat_ising import build_hard_target_qubo, load_instance, run_experiment

inst = load_instance("fácil")
model = build_hard_target_qubo(inst, lambda_=0.5, area_delta=0.01)
print(model.summary())

resultado = run_experiment(
    instance=["fácil", "médio"], solver="cpsat", seeds=[42],
    formulation="hard_targets", lambda_=0.5, enforce_budget=False,
    cpsat_time_limit=60, output_dir="results/notebook"
)
```

Os parâmetros são validados dentro da função, inclusive no notebook. Também é possível carregar outra instância com `instance="/caminho/contendo/cells.csv_e_meta.json"`.

### 6. Resultados, auditoria e retomada

- `results.jsonl`: uma linha compacta por unidade concluída ou certificado de inviabilidade.
- `runs/<chave>.json`: identidade, todas as amostras, melhores planos e certificados.
- `runs/<chave>.partial.jsonl`: lotes concluídos para retomada após interrupção.
- `embeddings/`: cache por grafo lógico e topologia alvo.
- `errors.jsonl`: falhas sem transformar unidade interrompida em resultado concluído.

`best_verified` é a categoria recomendada. Na formulação corrigida, exige as quatro metas originais, igualdades quantizadas e energias consistentes; o orçamento também é exigido somente se estiver ativo. O reparo determinístico altera somente folgas, nunca as células `x`. `all_samples` preserva as leituras cruas e `provenance`/`repair_audit` tornam o pós-processamento rastreável. `best_by_energy` pode ser inviável; `best_budget_feasible` não substitui `best_verified`.

A identidade resumível inclui formulação, instância, pesos, passos de quantização, solver, semente e limites. Resultados `completed` e certificados `infeasible` são reutilizados; falhas e `no_solution` não são provas permanentes. A estimativa de QPU inclui margem de 25%, mas não é garantia de cobrança; o híbrido tem contabilização própria.

### 7. Mapas e fluxos prontos

```bash
python -m pip install -r requirements-plotting.txt
python examples/plot_maps.py --instance facil --cells 787 798 799 800 801 803 811 --output mapas_facil.png
python examples/plot_maps.py --instance facil --result results/experimento/runs/CHAVE.json --output mapa_run.png

# Estimativa sem cliente, embedding ou submissão:
python examples/estimate_qpu.py --instance all --num-reads 1000 --seeds 42 43 44 --output estimativa_qpu.json

# Qubits lógicos das codificações, sem topologia física:
python examples/estimate_qubits.py --instance all --compare-encodings --output qubits_logicos.json

# Estimativa física offline em topologia Pegasus-16 representativa; não usa credenciais:
python examples/estimate_qubits.py --instance all --compare-encodings --target pegasus16 --embedding-timeout 300 --output qubits_fisicos_pegasus16.json

# Qubits físicos reais do embedding para a QPU configurada; não submete amostras:
python examples/estimate_qubits.py --instance all --target qpu --embedding-timeout 300 --output qubits_fisicos.json

# Sem QPU/Leap; mapas opcionais:
python examples/run_without_qpu.py --instance all --num-reads 1000 --cpsat-time-limit 60 --plot

# QPU somente: primeiro dry-run; depois, somente com confirmação explícita:
python examples/run_qpu_only.py --instance facil --num-reads 1000 --batch-size 500
python examples/run_qpu_only.py --instance facil --num-reads 1000 --batch-size 500 --confirmar-qpu --plot
```

Os três fluxos aceitam os parâmetros da formulação corrigida. O painel do mapa informa hectares por habitat, custo, se o orçamento foi imposto, todas as verificações e um `.audit.json`. Os pontos são centroides H3, não polígonos geográficos originais.

### 8. Baselines e resultados validados

```bash
# Enumeração exata da formulação corrigida no small:
python examples/exact_baseline.py --instance small --formulation hard_targets

# Baseline antigo, somente para soft_habitat_legacy:
python examples/run_bruteforce_easy.py
```

O arquivo `baselines/forca_bruta_metas_duras.json` reúne os ótimos exatos corrigidos de small e medium para a codificação padrão `linear_slack`. As células e o objetivo coincidem com a v2.1.0; a energia de referência mudou porque a constante e os termos quadráticos densos da penalidade antiga foram removidos. O comparador seleciona automaticamente a instância da run, e o mesmo arquivo pode ser usado diretamente pelo mapa:

```bash
python examples/compare_to_baseline.py --result results/experimento/runs/CHAVE.json --output results/comparacao.json
python examples/plot_maps.py --instance medio --result baselines/forca_bruta_metas_duras.json --output mapa_medio_otimo.png
```

O arquivo `baselines/forca_bruta_facil.json` pertence somente à formulação legada; para usá-lo, informe `--baseline baselines/forca_bruta_facil.json` em uma run também legada.

Resultados validados, com `lambda=0,5`, `area_delta=0,01`, `linear_slack` e sem orçamento:

- **small:** `[787,798,799,800,801,803,811]`, custo `30.206,60`, `F=0,2750456064918044`, 4/4 metas; enumeração exata e CP-SAT `OPTIMAL`, gap zero.
- **medium:** `[423,798,799,800,801,803,804,811,826]`, custo `37.536,30`, `F=0,21027724062552552`, 4/4 metas; CP-SAT `OPTIMAL`, gap zero.
- **Somente custo (`lambda=0`):** mínimos `26.015,00` no small e `37.453,50` no medium.
- **Orçamento antigo ativado:** small e medium retornam `INFEASIBLE`; nenhuma meta é relaxada para produzir uma solução.
- **large, teste de 10 s, semente 42 e um worker:** 42 células, custo `204.869,30`, `F=0,14474229600907007`, 4/4 metas e verificações aprovadas; 512 produtos e 804 variáveis CP-SAT, status `FEASIBLE`, gap relativo aproximado `3,24565`, **sem prova de otimalidade**.

Esses são resultados dos dados e pesos registrados, não garantia de desempenho em outras configurações. Nenhuma QPU ou chamada Leap foi usada na validação.

### 9. Verificação

```bash
python -m unittest discover -s tests -v
python examples/verify_formulation.py
python examples/exact_baseline.py --instance small
```

Os 18 testes não acessam QPU nem Leap. Com OR-Tools instalado, os três testes CP-SAT também são executados; sem ele, são ignorados com mensagem clara. A enumeração do medium contém cerca de 1,05 milhão de seleções; não use força bruta no large.

## English

### 1. Corrected model

Version 2.2.0 minimizes new-cell cost and maximizes local connectivity, while all four habitat-area minima are hard constraints. One binary variable `x_i` selects each free cell; protected cells are landscape constants and excluded cells are omitted. The former soft-target model remains available only through `--formulation soft_habitat_legacy`, and its results must not be mixed with corrected runs.

The objective is `F=eta*cost/C_scale−beta_E*S_E−beta_A*S_A`. By default, `eta=1`, `C_scale` is the sum of free-cell costs, and `beta_E=beta_A=lambda/(|E|+Σp_i)`, so `F=normalized_cost−lambda*K_loc`. With `lambda=0`, only cost is optimized. Custom beta values are used consistently in both the QUBO and the audit.

For each habitat, `A_h+Σ_i a_ih*x_i>=T_h`. Conservative area quantization uses `w_ih=floor(a_ih/Δa)` and `Rint_h=ceil((T_h−A_h)/Δa)`. The default `linear_slack` encoding adds a nonnegative integer deficit `d_h` with `Σ_i w_ih*x_i+d_h>=Rint_h` and `H=F+Σ_h P_H,h*d_h`. This removes the dense same-habitat quadratic terms. `squared_slack` preserves the v2.1.0 equality `g_h=Σ_i w_ih*x_i−Rint_h−s_h=0` and `H=F+Σ_h P_H,h*g_h²`. Penalties never replace exact post-sampling verification. Coarser area quantization can exclude original plans near a boundary.

Local connectivity does not certify one connected component or an ecological corridor. No quantum advantage is claimed.

### 2. Solvers and logical size

SA, tabu search, steepest descent, QPU quantum annealing and Leap Hybrid BQM share the QUBO/BQM. CP-SAT independently imposes the hard quantized habitat inequalities in `linear_slack` mode (or the v2.1.0 equalities in `squared_slack` mode) and exact product linearizations for connectivity edges. Constraint penalties are absent from its feasible-subspace objective. Real coefficients are scaled to integers (`10^12` by default), with explicit rejection of silent zeroing or int64 overflow. `OPTIMAL` concerns the scaled integer objective; `FEASIBLE`, `INFEASIBLE` and `UNKNOWN` are reported distinctly.

Without a budget cap and with `Δa=0.01 ha`, the default `linear_slack` logical sizes are small 84 variables/23 couplers, medium 93/40 and large 284/512. The old `squared_slack` encoding uses 83/1,455, 95/2,159 and 292/35,055 respectively. Physical qubits still depend on the selected QPU topology and minor embedding; `examples/estimate_qubits.py --target qpu` reports the actual embedding without submitting samples.

### 3. Quick start

```bash
cd habitat_ising
python run.py --instance easy --solver sa --num-reads 1000 --dry-run
python run.py --instance medium --solver sa,tabu,local --num-reads 1000
python -m pip install -r requirements-cpsat.txt
python run.py --instance easy,medium --solver cpsat --cpsat-time-limit 60 --cpsat-workers 1
python -m pip install -r requirements.txt
# Keep DWAVE_API_TOKEN outside the source tree.
python run.py --instance medium --solver qpu --num-reads 1000 --batch-size 500 --dry-run
```

`--dry-run` creates no client/sampler, performs no embedding search, writes no results and submits nothing. `classical_all` includes SA, tabu, local and CP-SAT; `all` includes six solvers. CP-SAT and hybrid make one call per seed and ignore `num_reads`. QPU submission requires a separate, explicit user decision.

### 4. Outputs, maps and exact references

`best_verified` requires all active constraints and consistent energies. Deterministic repair changes slack bits only, preserves selected cells `x`, and retains raw reads and provenance. Completed units and infeasibility certificates resume safely; formulation and all scientific parameters are part of each run key.

For maps, install `requirements-plotting.txt` and run:

```bash
python examples/plot_maps.py --instance easy --cells 787 798 799 800 801 803 811
```

The panel reports habitat hectares, cost, budget enforcement, every check and a companion audit JSON. Maps use H3 centroids, not original polygons.

Ready workflows: `examples/estimate_qpu.py` performs only QPU estimation; `examples/run_without_qpu.py` runs classical methods; `examples/run_qpu_only.py` submits nothing unless `--confirmar-qpu` is present; `examples/estimate_qubits.py` reports logical resources and, with `--target qpu`, actual physical embedding qubits without sampling. All expose the corrected formulation parameters and `--constraint-encoding linear_slack|squared_slack`.

Use `python examples/exact_baseline.py --instance small` to reproduce the corrected small reference. `baselines/forca_bruta_metas_duras.json` contains the exhaustive small and medium optima for `linear_slack`; it is the comparator default and can also be passed directly to `plot_maps.py --result`. The comparator selects the instance automatically. `baselines/forca_bruta_facil.json` and `run_bruteforce_easy.py` belong to the legacy model only.

Validation found corrected small and medium CP-SAT optima with zero gap and all four targets met. Minimum feasible costs with `lambda=0` are 26,015.0 and 37,453.5. Enabling the old budgets makes small and medium `INFEASIBLE`. A controlled 10-second large run returned a verified four-target incumbent with status `FEASIBLE`, not proven optimal. All 18 tests avoid QPU/Leap; CP-SAT tests run when optional OR-Tools is installed.

## Español

### 1. Modelo corregido

La versión 2.2.0 minimiza el costo de nuevas celdas y maximiza la conectividad local; las cuatro áreas mínimas por hábitat son restricciones duras. Cada celda libre tiene una variable binaria `x_i`; las protegidas son constantes y las excluidas no participan. El modelo anterior de metas suaves solo se reproduce con `--formulation soft_habitat_legacy`, sin mezclar sus resultados con los corregidos.

El objetivo es `F=eta*costo/C_escala−beta_E*S_E−beta_A*S_A`. Por defecto, `eta=1`, `C_escala` es la suma de costos y `beta_E=beta_A=lambda/(|E|+Σp_i)`, de modo que `F=costo_normalizado−lambda*K_loc`. Con `lambda=0`, solo se optimiza el costo. Los betas personalizados se aplican igualmente al QUBO y a la auditoría.

Para cada hábitat se exige `A_h+Σ_i a_ih*x_i>=T_h`. La cuantización conservadora usa `w_ih=floor(a_ih/Δa)` y `Rint_h=ceil((T_h−A_h)/Δa)`. La codificación predeterminada `linear_slack` añade un déficit entero no negativo `d_h`, con `Σ_i w_ih*x_i+d_h>=Rint_h` y `H=F+Σ_h P_H,h*d_h`, evitando acopladores cuadráticos densos. La opción `squared_slack` conserva la igualdad cuadrática de la v2.1.0. Las penalizaciones no sustituyen la verificación exacta. Una cuantización gruesa puede excluir planes originales cercanos al límite.

La conectividad local no certifica un componente único ni un corredor ecológico. No se declara ventaja cuántica.

### 2. Solvers y tamaño lógico

SA, búsqueda tabú, descenso local, quantum annealing en QPU y Leap Hybrid BQM comparten el QUBO/BQM. CP-SAT impone independientemente las desigualdades duras cuantizadas en modo `linear_slack` (o las igualdades de la v2.1.0 en modo `squared_slack`) y linealiza los productos de conectividad. Las penalizaciones de restricciones no se incluyen en su objetivo factible. Los coeficientes se escalan a enteros (`10^12` por defecto), rechazando anulaciones silenciosas y desbordamientos int64. `OPTIMAL` se refiere al objetivo entero escalado; `FEASIBLE`, `INFEASIBLE` y `UNKNOWN` se reportan por separado.

Sin presupuesto y con `Δa=0,01 ha`, la codificación predeterminada `linear_slack` tiene 84 variables/23 acopladores en small, 93/40 en medium y 284/512 en large. La codificación antigua `squared_slack` tiene 83/1.455, 95/2.159 y 292/35.055, respectivamente. Los qubits físicos dependen de la topología QPU y del embedding; `examples/estimate_qubits.py --target qpu` informa el embedding real sin enviar muestras.

### 3. Inicio rápido

```bash
cd habitat_ising
python run.py --instance facil --solver sa --num-reads 1000 --seco
python run.py --instance medio --solver sa,tabu,local --num-reads 1000
python -m pip install -r requirements-cpsat.txt
python run.py --instance facil,medio --solver cpsat --cpsat-time-limit 60 --cpsat-workers 1
python -m pip install -r requirements.txt
# Configure DWAVE_API_TOKEN fuera del código.
python run.py --instance medio --solver qpu --num-reads 1000 --batch-size 500 --seco
```

`--seco` no crea cliente/sampler, no busca embeddings, no escribe resultados y no envía trabajos. `classical_all` incluye SA, tabú, local y CP-SAT; `all` incluye seis solvers. CP-SAT e híbrido hacen una llamada por semilla e ignoran `num_reads`. El envío real a QPU exige una decisión explícita del usuario.

### 4. Resultados, mapas y referencias exactas

`best_verified` exige todas las restricciones activas y energías consistentes. La reparación determinista cambia solo holguras, conserva las celdas `x` y mantiene lecturas crudas y procedencia. La reanudación reutiliza unidades completas y certificados de inviabilidad; la formulación y todos los parámetros científicos forman parte de la clave.

Para mapas, instale `requirements-plotting.txt` y ejecute:

```bash
python examples/plot_maps.py --instance facil --cells 787 798 799 800 801 803 811
```

El panel muestra hectáreas, costo, aplicación del presupuesto, todas las verificaciones y un JSON de auditoría. Se dibujan centroides H3, no polígonos originales.

Flujos listos: `examples/estimate_qpu.py` solo estima QPU; `examples/run_without_qpu.py` ejecuta métodos clásicos; `examples/run_qpu_only.py` no envía nada sin `--confirmar-qpu`; `examples/estimate_qubits.py` informa recursos lógicos y, con `--target qpu`, qubits físicos del embedding real sin muestreo. Todos aceptan los parámetros del modelo corregido y `--constraint-encoding linear_slack|squared_slack`.

Use `python examples/exact_baseline.py --instance small` para reproducir la referencia small corregida. `baselines/forca_bruta_metas_duras.json` contiene los óptimos exhaustivos de small y medium para `linear_slack`; es la referencia predeterminada del comparador y también puede pasarse directamente a `plot_maps.py --result`. El comparador selecciona la instancia automáticamente. `baselines/forca_bruta_facil.json` y `run_bruteforce_easy.py` pertenecen exclusivamente al modelo legado.

La validación obtuvo óptimos CP-SAT corregidos con gap cero y 4/4 metas en small y medium. Con `lambda=0`, los costos mínimos factibles son 26.015,0 y 37.453,5. Al activar los presupuestos antiguos, small y medium son `INFEASIBLE`. Una prueba large de 10 s devolvió un incumbente verificado con cuatro metas, pero `FEASIBLE`, sin prueba de optimalidad. Las 18 pruebas evitan QPU/Leap; las pruebas CP-SAT se ejecutan cuando OR-Tools opcional está instalado.
