# Canvis fets per millorar el model

## Optimimtzació

### PyTorch (torch.optim) ofrece varios optimizadores:
- Adagrad
- Adam
- SGD — descenso de gradiente estocástico, opcionalmente con momentum y Nesterov.
- RMSprop — media móvil del cuadrado del gradiente, útil en RNNs.
- Adadelta — extensión de Adagrad que evita el decaimiento monótono del learning rate.
- AdamW — variante de Adam con weight decay desacoplado (mejor regularización).
- NAdam — Adam con momentum de Nesterov.
- RAdam — Adam con rectificación de la varianza del learning rate (más estable al inicio).
- Adamax — variante de Adam basada en norma infinita.
- ASGD — SGD promediado (Averaged SGD).
- Rprop — resilient backpropagation, ajusta el paso según el signo del gradiente.
- LBFGS — método quasi-Newton, útil para problemas pequeños donde se puede permitir más coste computacional por paso

## Loss function

PyTorch (torch.nn) ofrece varias funciones de pérdida según el tipo de problema:

### Clasificación
- NLLLoss — Negative Log Likelihood. Requiere que la salida del modelo ya pase por LogSoftmax (como en tu caso).
- CrossEntropyLoss — combina LogSoftmax + NLLLoss en una sola operación. Si usas esta, el modelo debe devolver logits "crudos" (sin LogSoftmax al final).
- BCELoss — Binary Cross Entropy, para clasificación binaria (espera probabilidades, 0 a 1).
- BCEWithLogitsLoss — como BCELoss pero aplica Sigmoid internamente (más estable numéricamente).
- MultiMarginLoss — para clasificación multi-clase basada en margen (SVM-like).
### KLDivLoss — divergencia Kullback-Leibler, para comparar distribuciones de probabilidad.
- Regresión
- MSELoss — error cuadrático medio.
- L1Loss — error absoluto medio.
- SmoothL1Loss / HuberLoss — combinan L1 y L2, menos sensibles a outliers.
### Otras
- CTCLoss — para secuencias de longitud variable (reconocimiento de voz/texto).
- TripletMarginLoss — para aprendizaje por similitud (embeddings).
- CosineEmbeddingLoss — basada en similitud coseno entre vectores.

#### En tu caso
Como tu modelo (Net.MyModel) ya aplica LogSoftmax en la salida, NLLLoss es correcto. Si en el futuro quitas el LogSoftmax del modelo, deberías cambiar a:
criterion = nn.CrossEntropyLoss()
Ambas opciones dan resultados equivalentes, pero CrossEntropyLoss es más común porque es numéricamente más estable y evita tener que modificar la arquitectura del modelo.

## Historia del model

### Aplicarem Loss function:
CrossEntropyLoss combina dos operaciones en una sola función de pérdida para clasificación multi-clase:
- LogSoftmax — convierte los logits crudos (salida sin normalizar de la red) en log-probabilidades.
- NLLLoss (Negative Log Likelihood) — toma el log-probabilidad de la clase correcta y la niega.
### Aplicarem Adaptative optimizers: Adam
- SGD Fatal
- AdamW no tant bona com Adam

### Execució del model amb diferents hparams
1. HParams inicials:
```python
hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'batch_size': 64,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 16,   # Assuming 64x64 images
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
    }
```
- Evolucion de la perdida general epoch 1: avg_loss avg_accuracy: 2.6691 0.1022
- Evolucion de la perdida general epoch 2: avg_loss avg_accuracy: 2.0642 0.3567
- Evolucion de la perdida general epoch 3: avg_loss avg_accuracy: 1.6668 0.4707
- Evolucion de la perdida general epoch 4: avg_loss avg_accuracy: 1.5219 0.5204
- Evolucion de la perdida general epoch 5: avg_loss avg_accuracy: 1.4276 0.5457
- Evolucion de la perdida general epoch 6: avg_loss avg_accuracy: 1.3266 0.5751
- Evolucion de la perdida general epoch 7: avg_loss avg_accuracy: 1.2396 0.6058
- Evolucion de la perdida general epoch 8: avg_loss avg_accuracy: 1.1522 0.6214
- Evolucion de la perdida general epoch 9: avg_loss avg_accuracy: 1.0628 0.6524
- Evolucion de la perdida general epoch 10: avg_loss avg_accuracy: 0.9623 0.6807

Model training  avg_accuracy:  0.6807 -> 68%

2. hparams canvis respecte original 
 - batch size de 64 a 32:

```python
hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 16,   # Assuming 64x64 images
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
    }
```
- Evolucion de la perdida general epoch 10: avg_loss avg_accuracy: 0.5504 0.8141

Model training  avg_accuracy:  0.8141 -> 81%
Model verifying: avg_accuracy:  0.7302 -> 73%

3. hparams canvis respecte original
 - batch size de 64 a 32
 - convolution_out_channels from 16 to 64

```python
hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 64,   # Assuming 64x64 images
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
    }
```
- Evolucion de la perdida general epoch 10: avg_loss avg_accuracy: 0.2556 0.9184

Model training  avg_accuracy: 0.9370 -> 93%
Model verifying: avg_accuracy:  0.9470 -> 94%

4. hparams canvis respecte original
 - batch size de 32 a 64
 - convolution_out_channels from 16 to 128

```python
hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 128,   # Assuming 64x64 images
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
    }
```
Model training  avg_accuracy: 0.9046 -> 90%
Model verifying: avg_accuracy:  0.9248 -> 92%

5. hparams canvis respecte original
 - batch size de 32 a 64
 - convolution_out_channels from 16 to 64
 - learning_rate from 1e-4 to 1e-3

```python
hparams = {
        'num_epochs': 10,
        'learning_rate': 1e-3,
        'batch_size': 32,
        'input_channels': 1,  # Assuming grayscale images
        'input_height': 64,   # Assuming 64x64 images
        'image_width': 64,   # Assuming 64x64 images
        'convolution_out_channels': 64,   # Assuming 64x64 images 16 -> 64, 32 -> 128
        'output_classes': 15,  # Assuming 10 classes for classification
        'hidden_size': 128,
    }
```

### Resultats

| HParams                                                                  | Training Accuracy | Test Accuracy |
|--------------------------------------------------------------------------|-------------------|---------------|
| 1 Batch size 64,   Conv out channels 16 , lr 1e-4, hidden_size 128, relu | 68%               | 73%           |
| 2 Batch size 32,  Conv out channels 16 , lr 1e-4  , hidden_size 128    , relu  | 81%               | 73%           |
| 3 Batch size 32, Conv out channels 64, lr 1e-4 , hidden_size 128  , relu       | 93%               | 94%           |
| 4 Batch size 32, Conv out channels 128, lr 1e-4  , hidden_size 128  , relu     | 90%               | 92%           |
| 5 Batch size 32, Conv out channels 64, lr 1e-3  , hidden_size 128  , relu      | 98.2%            | 98.6%        |