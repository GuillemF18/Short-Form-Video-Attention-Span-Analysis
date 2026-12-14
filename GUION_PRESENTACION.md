# Guion Completo de Presentación (Diapositiva por Diapositiva + Q&A)

**Proyecto:** *Short-Form Media Habits & Cognitive Performance Decay*  
**Autores:** Abril Parages Ripodas (`NIU: 1789076`) & Guillem Fernández Romans (`NIU: 1794663`)  
**Duración objetivo:** **10 minutos totales** + turno final de preguntas del tribunal.  
**Soporte visual:** [final_project/presentation/index.html](final_project/presentation/index.html) (`9` diapositivas).

---

## Reparto Orientativo de los 10 Minutos (Ambos Presentan)

| Bloque | Diapositivas | Tiempo | Quién presenta (sugerido) |
| :--- | :--- | :---: | :--- |
| **Parte 1 — Problema, Datos y Baselines** | **1, 2, 3 y 4** *(Portada, Matriz X/Y, Desbalance/Métrica, Preliminares)* | **~4 min 30 s** | **Persona A** (p. ej. Abril) |
| **Parte 2 — Tuning, Resultados, Ablation y Cierre** | **5, 6, 7, 8 y 9** *(Metaparámetros, Benchmark/Matriz, Importancia/Ablation, RF en vivo, Conclusiones)* | **~5 min 30 s** | **Persona B** (p. ej. Guillem) |

> *(Podéis intercambiar los bloques como queráis; lo importante según la rúbrica es que presentéis los dos, no superar 10 minutos, no mostrar código y dedicar la mayor parte del tiempo a modelos y resultados).*

---

## Diapositiva 1 — Portada

### Qué hay en pantalla
- Título: *Short-Form Media Habits & Cognitive Performance Decay*.
- Nuestros nombres y NIUs debajo del título.
- Objetivo (`cognitive_decay_tier` con las 4 clases: `Normal / Intact Focus`, `Mild Attentional Strain`, `Severe Focus Fragmentation`, `Acute Brain Rot / Executive Burnout`).
- Esquema de lo que hacemos: `DummyClassifier`, `1. Logistic Regression (L2)`, `2. SVM (RBF Kernel)`, `3. Random Forest (100 trees)`, `+ Voting Classifier (Hard & Soft)` y `+ Systematic Ablation Studies`.
- Nota sobre dataset sintético (`9,000` registros).

### Qué decir (~40 segundos)
> *"Hola a todos, somos Abril y Guillem y vamos a presentar nuestro proyecto sobre cómo los hábitos diarios en redes de vídeo corto y los marcadores de neurofatiga se relacionan con el deterioro atencional.*  
> *Nuestro objetivo es resolver un problema de **clasificación multiclase** para predecir la variable `cognitive_decay_tier`, dividida en cuatro niveles ordinales de severidad: Normal, Mild, Severe y Acute.*  
> *Para ello partimos de un baseline ciego (`DummyClassifier`), comparamos tres modelos principales —`Logistic Regression`, `SVM` con kernel `RBF` y `Random Forest`—, los combinamos en un `Voting Classifier` tanto Hard como Soft, y terminamos con estudios sistemáticos de ablación.*  
> *Antes de empezar queremos dejar claro que los `9,000` registros provienen de un dataset sintético de Kaggle generado mediante ecuaciones diferenciales psicofísicas calibradas sobre literatura `SART`; por tanto, nuestras conclusiones describen la dinámica matemática de esta simulación y no representan pacientes clínicos reales."*

### Justificación técnica
- **Por qué empezamos declarando el origen sintético:** las instrucciones del curso y el análisis crítico exigen reconocer las limitaciones de los datos sintéticos desde el principio (y explicar por qué luego obtenemos métricas limpias del `~0.92` sin saltos graves entre clases).
- **Por qué solo clasificación:** aunque existe una columna continua (`attention_retention_pct`), enfocamos toda la fase de modelado en clasificar el nivel de riesgo (`cognitive_decay_tier`), alineado con nuestra hipótesis de triaje en cuatro categorías.

---

## Diapositiva 2 — Organización de Datos (`19 Raw Columns → 20 Inputs (X) + 2 Targets (Y)`)

### Qué hay en pantalla
- Tabla visual en 3 colores sin texto extra:
  - **Azul (`X`, 20 features):** `12` numéricas originales (incluyendo las `4` de neurofatiga), `3` creadas (*engineered*) y `5` columnas *one-hot*.
  - **Rojo (Excluidas, 3 columnas):** `participant_id`, `sustained_attention_span_sec`, `bedtime_scroll_min`.
  - **Verde (`Y`, 2 columnas):** `attention_retention_pct` *(no usada en los modelos)* y `cognitive_decay_tier` *(target real de clasificación)*.

### Qué decir (~1 minuto)
> *"El CSV original tenía `9,000` filas y `19` columnas, sin valores nulos ni participantes duplicados. En este esquema en tres colores resumimos cómo preparamos la matriz final de entrada `X` (`20` variables) y qué dejamos fuera:*  
> - *En **rojo**, excluimos tres columnas: `participant_id` por ser solo un identificador; `sustained_attention_span_sec` porque mide exactamente lo mismo que el porcentaje de retención en segundos (correlación $r = 0.999999$), lo que introduciría data leakage; y `bedtime_scroll_min` porque la pasamos a horas.*  
> - *En **azul**, nuestra matriz `X` de `20` variables combina `12` numéricas originales —ocho de hábitos/sueño/edad y cuatro marcadores de neurofatiga—, `3` features creadas por nosotros (`daily_estimated_swipes`, `bedtime_scroll_hours` en las mismas unidades que el sueño, y `short_form_ratio` como proporción del tiempo de pantalla), más `5` variables binarias por One-Hot Encoding usando `drop_first` (tres dummies de plataforma tomando `Instagram Reels` como referencia, y dos de género tomando `Female` como referencia).*  
> - *Y en **verde**, el target que predecimos con todos los modelos es `cognitive_decay_tier`."*

### Justificación técnica
- **Por qué `drop_first=True` en One-Hot:** si metemos las 4 categorías de plataforma a la vez, la suma de las 4 siempre vale `1`, generando colinealidad perfecta (*dummy variable trap*) que rompe matrices en modelos lineales como `Logistic Regression`. Dejar 3 dummies evita esa redundancia sin perder ninguna información.
- **Por qué `daily_estimated_swipes` (`swipes/min × horas × 60`):** combina volumen total con velocidad de *swipe*, creando una señal multiplicativa muy potente incluso para modelos lineales.
- **Política de outliers (`1.5 × IQR`):** en el Notebook 1 comprobamos que existen usuarios extremos (`8.07%` en `swipes_per_minute`, `2.71%` en `daily_short_form_hours`), pero **decidimos mantenerlos** porque no son errores de sensor: son precisamente los casos de uso intensivo que generan los estados graves.

---

## Diapositiva 3 — Desbalance de Clases y Elección de Métrica (`Accuracy ❌ | Macro F1 ✅`)

### Qué hay en pantalla
- Gráfico de barras con los conteos exactos sobre `N = 9,000`:
  - `Normal`: `3,863` (`42.92%`)
  - `Mild`: `3,677` (`40.86%`)
  - `Severe`: `1,355` (`15.06%`)
  - `Acute`: `105` (`1.17%`)
- A la derecha: `1. Stratification (80/20 Split)`, `2. Accuracy Paradox (Accuracy ❌ | Macro F1 ✅)`, `3. Cross-Validation Objective`.

### Qué decir (~1 minuto)
> *"Al inspeccionar el target vemos un desbalance muy fuerte: `Normal` y `Mild` concentran casi el `84%` de los datos, `Severe` es el `15.1%`, y la clase más crítica, **`Acute`**, son solo **`105` usuarios (`1.17%`)**.*  
> *Esto condiciona tres decisiones clave para todo el resto del proyecto:*  
> 1. *Aplicamos un **split estratificado 80/20** (`7,200` Train / `1,800` Test), asegurando exactamente las mismas proporciones y preservando los `21` casos `Acute` dentro del Test, además de ajustar el `StandardScaler` únicamente sobre Train para evitar fuga de información.*  
> 2. *Nos encontramos de lleno con la **Accuracy Paradox**: si un modelo tonto (`Dummy`) predice siempre `Normal` sin mirar `X`, ya acierta un **`42.94%` de Accuracy**, pero su **`Macro F1` cae a `0.1502`** porque detecta cero casos críticos. Y un modelo que acertara todas las clases menos `Acute` seguiría rondando casi el `99%` de Accuracy.*  
> 3. *Por eso **descartamos por completo la Accuracy** como métrica de evaluación en el trabajo y usamos **`Macro F1`**: promedia el F1 por igual entre las 4 clases (`25%` cada una), de modo que ignorar la clase `Acute` desploma la nota. Todas nuestras búsquedas en Cross-Validation optimizan `Macro F1`."*

### Justificación técnica
- **Por qué `Macro F1` y no `Weighted F1`:** `Weighted F1` pondera cada clase por su tamaño (`42.9%`, `40.9%`, `15.1%`, `1.2%`), reproduciendo el mismo problema de invisibilizar `Acute`. **`Macro F1`** da exactamente un `1/4` (`25%`) a cada tier.

---

## Diapositiva 4 — Resultados Preliminares y Parámetros por Defecto

### Qué hay en pantalla
- Izquierda: Tabla de resultados preliminares (`Test Macro F1`):
  - `Dummy (Majority Class)`: `0.1502`
  - `Logistic Regression (C = 1.0)`: `0.8630`
  - `SVM RBF (C = 1.0, gamma = scale)`: `0.8285`
  - `Random Forest (100 trees, depth = None)`: `0.9268`
- Derecha: Lista de parámetros por defecto usados (`Dummy`, `LogReg`, `SVM RBF`, `Random Forest`).

### Qué decir (~1 minuto)
> *"Antes de ajustar nada, probamos los modelos con sus parámetros por defecto sobre las variables ya estandarizadas para tener una primera referencia contra el suelo del `Dummy` (`0.1502`):*  
> - *`Logistic Regression` con regularización L2 estándar (`C = 1.0`) sube ya hasta `0.8630` de Macro F1.*  
> - *`SVM` con kernel radial (`C = 1.0` y `gamma='scale'`, que sobre `20` columnas escaladas equivale a `1/20 = 0.05`) obtiene `0.8285`.*  
> - *Y `Random Forest` con `100` árboles por entropía sin límite de profundidad (`max_depth=None`, `min_samples_leaf=1`) saca `0.9268` en Test… **pero memoriza el `100%` del Train**, es decir, tiene sobreajuste.*  
> *Los resultados preliminares ya son altos porque los datos sintéticos estandarizados caen cerca de escalas razonables, pero este diagnóstico demuestra que hay margen para regularizar y ajustar bien los metaparámetros."*

### Justificación técnica
- **Por qué aparecen buenas cifras ya en preliminares:** con `StandardScaler` (`media = 0`, `varianza = 1`), `C = 1.0` y `gamma = 'scale' = 0.05` ya están en la zona razonable del espacio, y el dataset sintético tiene fronteras limpias. Pero sin *tuning*, `LogReg` fallaba más en `Acute` (`15/21`), `SVM` también (`12/21`) y `Random Forest` memorizaba el `100%` del conjunto de entrenamiento (`7.33` puntos de brecha Train–Test).

---

## Diapositiva 5 — Exploración de Metaparámetros y Resultados Finales (`CV` en Train)

### Qué hay en pantalla
- Arriba: Los `3` gráficos de Cross-Validation (`LogReg CV Macro F1 vs C`, `SVM RBF Heatmap C × gamma`, `Random Forest Heatmap max_depth × min_samples_leaf`).
- Abajo izquierda: Justificación a priori de cada rejilla desde nuestros datos/EDA.
- Abajo derecha: Tabla final tras tuneo (`Dummy: 0.1502`, `LogReg C=100.0: 0.8690`, `SVM RBF C=5.0, gamma=0.01: 0.8379`, `Random Forest depth=14, leaf=3: 0.9246`).

### Qué decir (~1 min 30 s)
> *"Para no probar hiperparámetros a ciegas, diseñamos cada búsqueda de Cross-Validation estrictamente sobre el Train (`7,200` filas) basándonos en lo observado en el EDA:*  
> 1. *En **`Logistic Regression`** barrimos órdenes de magnitud de `C` desde `0.001` hasta `100` (5-fold): sabíamos por el mapa de correlación que varias variables tienen colinealidad extrema ($r = 0.90\text{–}0.95$). `C` pequeño prueba si frenar mucho los pesos estabiliza el modelo frente a esa colinealidad, mientras `C` grande comprueba si con `7,200` muestras podemos soltar la penalización para ajustar fronteras más precisas. El ganador es `C = 100.0`, llegando a **`0.8690`**.*  
> 2. *En **`SVM RBF`** (3-fold) sabemos analíticamente que al tener `20` variables estandarizadas a varianza `1`, el valor central `gamma='scale'` es `1/20 = 0.05`. Por eso centramos la búsqueda de `gamma` alrededor de `0.05` (`0.01` a `0.1`) para controlar lo suave o local que es la frontera curva, junto con `C` entre `0.5` y `10` para tolerar mayor o menor solapamiento entre clases vecinas. Gana `C = 5.0, gamma = 0.01` (frontera amplia y suave), subiendo a **`0.8379`**.*  
> 3. *En **`Random Forest`** (3-fold, `100` árboles por entropía) razonamos la profundidad máxima sabiendo que con `7,200` filas un árbol binario completo ronda $\log_2(7200) \approx 13$ niveles: por eso probamos `max_depth` en `6, 10, 14` frente a `None`. Y como la clase `Acute` solo tiene `84` casos en Train (`~56` por fold), no podíamos poner hojas grandes de `30` o `50` muestras sin borrar la clase minoritaria; por eso elegimos `min_samples_leaf` pequeños (`1, 3, 5`). Gana **`max_depth = 14, min_samples_leaf = 3`**, líder en CV (`0.9297`) y con **`0.9246` Macro F1 en Test**, curando la memorización del `100%` en Train."*

### Justificación técnica (resumen clave)
- **Por qué en RF el Macro F1 pasa de `0.9268` (preliminar) a `0.9246` (tuneado):** al regularizar (`depth=14, leaf=3`), eliminamos la memorización del `100%` en Train (`98.25%` Train) y mejoramos la CV y precisión global en Test (`1,675/1,800` aciertos), variando apenas en `1` usuario de los `21` casos `Acute` (`19/21 → 18/21`), lo que mueve ligeramente la media macro por el peso del `25%` de esa clase.

---

## Diapositiva 6 — Comparativa Global (`Voting Classifier`) y Matriz de Confusión

### Qué hay en pantalla
- Izquierda: Gráfico de barras `Test Macro F1` (`LogReg 0.8690`, `SVM RBF 0.8379`, `Random Forest 0.9246`, `Voting Hard 0.8851`, `Voting Soft 0.8829`).
- Derecha: Matriz de confusión del mejor modelo (`Random Forest`): diagonal verde **`744`, `669`, `244`, `18`**.

### Qué decir (~1 minuto)
> *"En esta gráfica comparamos todos los modelos finales junto con nuestro **`Voting Classifier`**, combinando los tres modelos anteriores tanto por voto mayoritario (**Hard Voting**, `0.8851`) como promediando probabilidades (**Soft Voting**, `0.8829`).*  
> *Observamos dos conclusiones claras:*  
> 1. *Tanto `Hard` como `Soft Voting` superan a `LogReg` y a `SVM RBF`, pero **ninguno supera al `Random Forest` en solitario (`0.9246`)**. Esto tiene todo el sentido: al votar con pesos iguales `[1, 1, 1]`, los dos modelos más débiles (`0.84` y `0.87`) superan 2 contra 1 al Random Forest en fronteras no lineales difíciles (`Acute` baja de `18/21` a `16/21`).*  
> 2. *Mirando la matriz de confusión de `Random Forest` a la derecha, todos los aciertos están concentrados en la diagonal (`744, 669, 244, 18`), detecta **`18 de 21` casos `Acute` con `100%` de precisión** (`0` falsos positivos), y lo más importante en seguridad: comete **`0` errores de salto grave** ($\ge 2$ niveles). Ninguna persona sana se clasifica nunca como `Severe` ni `Acute`: todos los errores son solo entre categorías contiguas."*

### Justificación técnica
- **Por qué falla más `SVM RBF` en `Macro F1` (`0.8379`):** al basarse en distancias con kernel gaussiano y tener clases muy desbalanceadas, prioriza las regiones densas de `Normal` y `Mild` y pierde *recall* en `Acute` (`13/21`).

---

## Diapositiva 7 — Importancia de Features (`Random Forest`) y Ablation Study (`3` configuraciones)

### Qué hay en pantalla
- Izquierda: Top 6 variables por importancia en Random Forest (`Dopamine Burnout 28.7%`, `Daily Swipes 18.6%`, `Task-Switch Delay 12.5%`, `Daily Hours 6.2%`, `Brain Fog 6.1%`, `Short-Form Ratio 4.2%`).
- Derecha: Ablation Study (`Full Model (20)`, `Causal Habits Only (16)`, `Fatigue Metrics Only (4)`) comparando `Random Forest` vs `Soft Voting`.
- Abajo: 3 tarjetas clave de interpretación.

### Qué decir (~1 min 15 s)
> *"Para abrir la 'caja negra' del modelo combinamos dos análisis:*  
> - *A la izquierda, la importancia de features del `Random Forest`: mide cuánto reduce cada variable la **entropía** (el desorden entre las 4 clases) ponderada por el número de muestras que pasan por cada corte y promediada entre los `100` árboles. Vemos que **`dopamine_burnout_index` (`28.7%`)**, **`daily_estimated_swipes` (`18.6%`)** y **`task_switch_latency_sec` (`12.5%`)** explican casi el `60%` de todas las decisiones, sin sufrir los cambios de signo por colinealidad de un modelo lineal.*  
> - *A la derecha, nuestro **Ablation Study** 'apaga' bloques completos de variables y reentrena:*  
>   1. *Si quitamos las 4 métricas de neurofatiga (**Causal Habits Only**, `16` features), Random Forest cae de `0.9246` a `0.7938` (`-0.1308`), confirmando que combinar hábitos causales con síntomas cognitivos es indispensable.*  
>   2. *Y si dejamos solo las 4 métricas de neurofatiga (**Fatigue Metrics Only**, `4` features), pasa algo muy interesante: al eliminar la colinealidad de las 16 variables de hábitos, **`Soft Voting` (`0.9091`) supera por fin a `Random Forest` (`0.8847`)** porque `Logistic Regression` y `SVM` dejan de confundirse y ayudan al conjunto."*

---

## Diapositiva 8 — Clasificador `Random Forest` Real en Vivo

### Qué hay en pantalla
- Izquierda: Botones de prueba del Test Set (`Test: Normal`, `Mild`, `Severe`, `Acute`) y los `6` *sliders* ordenados exactamente igual que el gráfico de la Diapositiva 7.
- Derecha: La predicción exacta de la clase (`cognitive_decay_tier`) + las probabilidades promedio de voto de los `100` árboles reales.

### Qué decir (~45 segundos)
> *"Para demostrar el modelo en funcionamiento real, hemos exportado los `100` árboles entrenados de nuestro mejor `Random Forest` y el `StandardScaler` de entrenamiento directamente aquí.*  
> *No predice ningún número inventado ni hace regresión: solo clasifica la categoría de severidad y muestra cómo se reparte la probabilidad media entre las hojas de los `100` árboles para cada clase. Los `6` sliders siguen exactamente el orden del Top 6 de importancia de la diapositiva anterior, y con los botones superiores podemos probar perfiles reales del Test Set, viendo cómo pasa de `Normal` a `Mild`, `Severe` o `Acute` con total coherencia."*

### Justificación técnica (por si preguntan cómo salen porcentajes en RF)
- Cada uno de los `100` árboles llega a una hoja final (`min_samples_leaf = 3`, `max_depth = 14`) donde puede haber mezcla proporcional de clases vecinas. `.predict_proba()` promedia esas proporciones a través de los `100` árboles, y la clase elegida es la barra con mayor porcentaje promedio.

---

## Diapositiva 9 — Conclusiones Críticas y Límite Científico

### Qué hay en pantalla
- Tres pilares: `1. Algorithmic Tradeoffs`, `2. Synthetic Data Appraisal`, `3. Actionable Policy Impact`.

### Qué decir (~45 segundos)
> *"En conclusión:*  
> 1. *El uso estricto de `Macro F1` tras detectar la Accuracy Paradox nos permitió comparar honestamente desde el suelo `0.1502` hasta nuestro ganador **`Random Forest` (`0.9246` Macro F1)** con cero saltos graves de severidad, y entender cuándo el `Soft Voting` brilla (subconjuntos limpios sin colinealidad como el de `4` métricas de fatiga, `0.9091`).*  
> 2. *A nivel crítico, este ajuste tan limpio refleja ecuaciones diferenciales suaves de la simulación sintética `SART`: en datos clínicos reales esperaríamos mayor ruido por estrés, sueño o factores individuales.*  
> 3. *Finalmente, dentro del comportamiento simulado, el deterioro no responde solo a las horas brutas frente a la pantalla, sino sobre todo a la intensidad del estímulo (`daily_estimated_swipes`) y la fatiga dopaminérgica acumulada. Muchas gracias, quedamos a disposición para vuestras preguntas."*

---

## Banco Completo de Preguntas del Tribunal (Q&A)

1. **¿Por qué eliminasteis la `Accuracy` de todas las evaluaciones posteriores?**  
   Porque en nuestro target la clase `Acute` solo supone el `1.17%` (`105/9,000`), mientras `Normal + Mild` suman el `83.8%`. Demostramos con el `DummyClassifier` que predecir siempre `Normal` logra `42.94%` de Accuracy pero apenas `0.1502` de Macro F1. Usar `Macro F1` da exactamente el mismo peso (`25%`) a los 4 tiers y evita maquillar errores graves en la clase crítica.

2. **¿Por qué los resultados preliminares (defaults) salen tan altos y parecidos a los modelos tuneados?**  
   Al haber estandarizado previamente todas las `20` variables (`StandardScaler`), los defaults de `sklearn` (`C=1.0`, `gamma='scale' = 1/20 = 0.05`) ya caen en la zona buena de unas fronteras sintéticas suaves. Aun así, el *tuning* subió la sensibilidad en `Acute` para `LogReg` (`15/21 → 17/21`) y `SVM RBF` (`12/21 → 13/21`), y en `Random Forest` eliminó la memorización del `100%` en Train del modelo sin poda (`max_depth=None`) logrando el máximo de CV (`0.9297` Macro F1).

3. **¿Por qué en `Random Forest` el Macro F1 preliminar (`0.9268`) parece `0.0022` mayor que el tuneado (`0.9246`)?**  
   El preliminar (`depth=None, leaf=1`) sobreajustaba al `100%` el Train, mientras el tuneado (`depth=14, leaf=3`) reduce ese *overfitting* y gana en Validación Cruzada (`0.9297` vs `0.9265`). Como `Acute` solo tiene `21` muestras en Test y pesa un `25%` en `Macro F1`, acertar `18/21` frente a `19/21` (`1` sola persona de diferencia) explica ese `0.0022`.

4. **¿Por qué elegisteis exactamente esos rangos de metaparámetros antes de probarlos?**  
   - **LogReg (`C: 0.001..100`):** en EDA detectamos colinealidad $r = 0.90\text{–}0.95$; había que contrastar penalización fuerte (estabilizar pesos) frente a débil (flexibilizar frontera con `7,200` filas vs `20` columnas).  
   - **SVM RBF (`C: 0.5..10`, `gamma: 0.01..0.1`):** con `20` features escaladas, `gamma='scale'` es exactamente `0.05`; por eso exploramos justo alrededor de `0.05` (`0.01` a `0.1`).  
   - **RF (`depth: 6, 10, 14, None`; `leaf: 1, 3, 5`):** un árbol binario completo para `7,200` datos tiene $\log_2(7200)\approx 13$ niveles, y como en Train solo hay `84` casos `Acute` (`~56` por fold en 3-fold CV), `min_samples_leaf` debía ser pequeño (`1–5`) para no impedir hojas de `Acute`.

5. **¿Por qué `VotingClassifier` (`0.8851` Hard / `0.8829` Soft) no mejora al mejor modelo individual (`Random Forest 0.9246`)?**  
   Porque combinamos con peso uniforme `[1, 1, 1]` un modelo muy fuerte para fronteras no lineales (`Random Forest`, `0.9246`) con dos modelos más débiles (`LogReg 0.8690` y `SVM RBF 0.8379`). En umbrales complejos, cuando los dos modelos más débiles coinciden en un error, superan `2`-a-`1` al Random Forest.

6. **Entonces, ¿sirve para algo el `VotingClassifier` en este problema?**  
   Sí, y lo demuestra nuestro **Ablation Study**: cuando quitamos las `16` variables colineales de hábitos y dejamos solo las `4` métricas de neurofatiga (`Fatigue Metrics Only`), **`Soft Voting` alcanza `0.9091` Macro F1 y supera a `Random Forest` (`0.8847`)**, porque la diversidad entre límites lineales, radiales y árboles suma cuando desaparece el ruido de colinealidad.

7. **¿Qué problema detectasteis con la multicolinealidad y cómo lo comprobasteis?**  
   En `LogReg` con regularización débil (`C = 100.0`), variables altamente correlacionadas ($r = 0.85\text{–}0.95$) como `brain_fog_score` o `short_form_ratio` invertían su signo al predecir `Acute`. Al aumentar la penalización L2 (`C = 0.1`), los signos volvían a ser coherentes, y comprobamos además que `Random Forest` es inmune a este problema en su ranking por entropía (`Notebook 2`).

8. **¿Por qué no hicisteis regresión sobre `attention_retention_pct` y qué es esa barra alta en el extremo izquierdo del histograma (`5.3%`) en el Notebook 1?**  
   Decidimos centrarnos únicamente en clasificación (`cognitive_decay_tier`) para abordar a fondo el problema de triaje multiclase con nuestras familias de modelos sin duplicar objetivos. Además, esa barra alta en `5.3%` es un **efecto suelo sintético (*floor effect*)**: el generador corta `sustained_attention_span_sec` en un mínimo fijo de `8.0` segundos (`430` registros clavados ahí, `8/150 = 5.3%`), lo que distorsionaría una regresión lineal ordinaria.

9. **¿Cómo evita vuestro proyecto el *data leakage*?**  
   1) Excluimos `sustained_attention_span_sec` ($r = 0.999999$ con el target continuo).  
   2) Hicimos el `train_test_split` estratificado al principio (Stage 1) manteniendo el Test (`1,800`) intacto hasta la evaluación final.  
   3) Ajustamos `StandardScaler` (`fit_transform`) **solo con Train**, aplicando únicamente `transform` al Test.  
   4) Toda búsqueda `GridSearchCV` se ejecutó únicamente sobre Train.

10. **En la Diapositiva 8, si el modelo solo predice clase, ¿por qué muestra probabilidades en barra?**  
    Porque `RandomForestClassifier` no solo devuelve una etiqueta: cada uno de los `100` árboles termina en una hoja (`min_samples_leaf = 3`) que guarda la proporción exacta de clases de entrenamiento que cayeron ahí. Al promediar esas proporciones en los `100` árboles obtenemos las probabilidades de clase reales (`.predict_proba()`), y la clase predicha es simplemente la mayor de ellas.

---

## Recordatorio Logístico para el Viernes

* **Formato de entrega de la presentación:** las instrucciones del profesorado indican subir la presentación antes del día de exposición en **`.pdf` o `.pptx`** (no conectar portátil ni USB en clase). Antes del viernes, recordad exportar las diapositivas de [index.html](final_project/presentation/index.html) a PDF o preparar su versión estática si no dejan usar HTML en vivo.
* **Informe escrito:** [final_project/report/REPORT.md](final_project/report/REPORT.md) ya incluye figuras incrustadas, cero código y está listo para exportar a PDF respetando el máximo de **5 páginas**.
