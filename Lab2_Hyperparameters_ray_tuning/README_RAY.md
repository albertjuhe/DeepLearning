# Execució amb Ray

Per executar el codi amb Ray, primer cal instal·lar la llibreria Ray si no està instal·lada. Pots fer-ho amb la següent comanda:
```bash
pip install ray
```
## Components del codi

### ASHAScheduler
ASHAScheduler (Asynchronous Successive Halving Algorithm) es un scheduler de Ray Tune que optimiza la búsqueda de hiperparámetros deteniendo anticipadamente los trials que van mal, para no desperdiciar recursos entrenándolos hasta el final.
#### Cómo funciona
Lanza varios trials (combinaciones de hiperparámetros) en paralelo.
Cada cierto número de iteraciones (epochs), compara el rendimiento (metric, aquí "loss") de todos los trials activos.
Elimina el peor porcentaje de trials (los que tienen peor loss) y deja que los mejores sigan entrenando más tiempo.
Repite este proceso varias veces, "reduciendo" progresivamente el número de trials vivos conforme avanzan las iteraciones.
Es "asíncrono" porque no espera a que todos los trials lleguen al mismo punto para comparar — puede tomar decisiones en cuanto tiene suficiente información de un subconjunto de trials.
Tus parámetros concretos:
```python
scheduler = ASHAScheduler(
    metric="loss",  # La métrica que queremos optimizar
    mode="min",     # Queremos minimizar la pérdida         
    max_t=10,       # Número máximo de iteraciones (epochs)
    grace_period=1, # Número mínimo de iteraciones antes de que un trial pueda ser
```

### Conclusions

#### Hay varias razones por las que Ray Tune puede no encontrar esa combinación exacta, aunque tú sí la probaste manualmente con éxito:
1. Espacio de búsqueda aleatorio y pocas muestras
```python
"learning_rate": tune.loguniform(1e-4, 1e-2),
```

learning_rate es un valor continuo, no discreto. La probabilidad de que Ray Tune muestree exactamente 1e-3 entre 10 trials (num_trials=10) es prácticamente nula. Puede acercarse (por ejemplo, 0.0012 o 0.0008), pero no dará justo ese valor.
Además, con solo 10 trials estás explorando una fracción minúscula de todas las combinaciones posibles de:
- out_features: 9 valores posibles
- convolution_out_channels: 4 valores posibles
- learning_rate: continuo
- batch_size: 3 valores posibles
Hay cientos de combinaciones discretas más el continuo de learning_rate, y solo pruebas 10. Es totalmente plausible que la combinación ganadora manual nunca haya sido muestreada.
 
2. ASHA puede descartar un trial bueno demasiado pronto
```python
scheduler = ASHAScheduler(
    max_t=hparams['num_epochs'],
    grace_period=1,
    reduction_factor=2,
)
```

Con grace_period=1, un trial solo tiene garantizado 1 epoch antes de poder ser eliminado.  Si esa combinación específica converge lento al principio (por ejemplo, necesita 3-4 epochs para despegar, como puede pasar con ciertos learning_rate/batch_size), ASHA puede matarla en la primera o segunda ronda de comparación aunque hubiera llegado a 0.98 de accuracy en el epoch 10, si en el epoch 1-2 su loss no está entre las mejores.
Esto es justo el trade-off de ASHA: gana en eficiencia (no gasta tiempo en trials malos) pero puede descartar una combinación que arrancó lenta y luego habría sido la mejor.
 
 
3. Estás optimizando por loss, no por accuracy
```python
tune_config=tune.TuneConfig(
    metric="loss",
    mode="min",
    ...
)
```

Es posible que el trial con menor loss no sea el mismo que el de mayor accuracy. Loss y accuracy no siempre están perfectamente correlacionados epoch a epoch, especialmente en etapas tempranas.
 
4. Posible bug: falta data_dir
partial(train_epoch_ray),
En tu código actual no le pasas data_dir a train_epoch_ray (en la conversación anterior sí lo hacías). Si train_epoch_ray necesita ese argumento para cargar los datos correctamente, esto podría estar afectando silenciosamente el entrenamiento de todos los trials (por ejemplo, usando datos distintos a los que usaste en sesion2.py). Revisa la firma de train_epoch_ray y si data_dir tiene un valor por defecto válido o si debería pasarse explícitamente.
#### Qué podrías hacer
- Aumentar grace_period (por ejemplo a 3-5) para dar más margen antes de descartar trials.
- Aumentar num_trials para cubrir más del espacio de búsqueda.
- Considerar tune.choice([1e-4, 5e-4, 1e-3, 5e-3, 1e-2]) en vez de loguniform, si quieres asegurar que se pruebe exactamente 1e-3.
- Verificar que data_dir se esté pasando correctamente a train_epoch_ray.


    
