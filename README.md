# Investigación sobre JAX

Investigación sobre **JAX** (Just-in-time Adaptive Linear Algebra), la librería de computación numérica desarrollada por Google.

---

## 📋 Contenido

Este repositorio contiene un notebook interactivo que cubre:

### 1. **Introducción a JAX**
- Definición y propósito de JAX
- Casos de uso principales
- Organizaciones que lo utilizan (DeepMind, Google Research)

### 2. **Características Principales**
- **API estilo NumPy**
- **Diferenciación Automática (autograd)**
- **Compilación JIT**
- **Vectorización automática**
- **Gestión de Pytrees**
- **Paralelización**
- **Alto rendimiento**

### 3. **Comparación con TensorFlow y PyTorch**

- Tabla comparativa con criterios clave
- Casos de uso ideales para cada framework

### 4. **Ecosistema de JAX**
- **Flax**: Redes neuronales modular y flexible (Google)
- **Haiku**: Redes neuronales estilo PyTorch (DeepMind)
- **Optax**: Optimizadores especializados
- **Chex**: Testing y validación
- **T5X**: Framework para modelos de lenguaje
- Integración con NumPy, SciPy, TensorBoard, Hugging Face Transformers

### 5. **Ejemplos Prácticos**

**Ejemplo 1: Entrenamiento de una neurona simple**
- Entrena un modelo lineal para aprender `y = 2x`
- Diferenciación automática con `grad()`, compilación JIT, descenso de gradiente manual
- Solo 1 peso (w) que converge a 2.0 en 50 iteraciones

**Ejemplo 2: Red neuronal multicapa con Flax**
- Entrena una red neuronal para aprender `y = x²`
- Arquitectura de Flax con 2 capas (16 neuronas), optimizador Adam, múltiples parámetros
- 100 datos de entrenamiento, 100 épocas, compilación JIT para velocidad

---

## 🚀 Inicio Rápido

### Requisitos
- Python 3.8+
- pip

### Instalación

```bash
pip install jax jaxlib flax optax
```

### Uso del Notebook

1. Abre `InvestigacionJAX_VLC.ipynb` en Google Colab
2. Ejecuta las celdas secuencialmente
3. Experimenta con los ejemplos prácticos

---

## 📚 Recursos Adicionales

- [Documentación oficial de JAX](https://jax.readthedocs.io/)
- [Repositorio de JAX](https://github.com/google/jax)
- [Flax Documentation](https://flax.readthedocs.io/)
- [Optax Documentation](https://optax.readthedocs.io/)
- [Guia para principiantes](https://github.com/ayushgun/learn-jax/)
---

## 🎯 Conclusiones

**JAX es ideal para:**
- ✅ Investigación avanzada en aprendizaje automático
- ✅ Modelos de alto rendimiento
- ✅ Proyectos que requieren diferenciación automática flexible
- ✅ Ambientes con GPUs/TPUs

**Comparado con:**
- **TensorFlow**: Mejor para producción a gran escala y despliegue
- **PyTorch**: Más popular en investigación convencional


--- 

**Autor:** Cristina Vacas López