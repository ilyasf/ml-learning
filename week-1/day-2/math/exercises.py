"""
Day 2 — Linear Algebra in ML Exercises
"""
import numpy as np

print("=" * 50)
print("Day 2: Linear Algebra Exercises")
print("=" * 50)

# ─────────────────────────────────────────────────
# Exercise 1: Dot product as similarity
# ─────────────────────────────────────────────────
print("\n[Exercise 1] Cosine Similarity")

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Вычисли cosine similarity между двумя векторами.
    cos(θ) = (a · b) / (||a|| * ||b||)
    Результат от -1 до 1. 1 = одинаковые направления.
    """
    # TODO: реализуй
    return None

a = np.array([1.0, 0.0, 0.0])
b = np.array([1.0, 0.0, 0.0])
c = np.array([0.0, 1.0, 0.0])
d = np.array([-1.0, 0.0, 0.0])

assert cosine_similarity(a, b) is not None, "Реализуй функцию"
assert np.isclose(cosine_similarity(a, b), 1.0), "Одинаковые векторы → 1.0"
assert np.isclose(cosine_similarity(a, c), 0.0), "Перпендикулярные → 0.0"
assert np.isclose(cosine_similarity(a, d), -1.0), "Противоположные → -1.0"
print("  ✅ Exercise 1 passed!")

# ─────────────────────────────────────────────────
# Exercise 2: Scaled dot-product (как в Attention)
# ─────────────────────────────────────────────────
print("\n[Exercise 2] Scaled Dot-Product Attention Score")

def attention_score(q: np.ndarray, k: np.ndarray) -> float:
    """
    Вычисли attention score: (q · k) / sqrt(d)
    где d — размерность векторов.
    Это core операция в Transformer attention.
    """
    # TODO: реализуй
    return None

q = np.array([1.0, 0.0, 1.0, 0.0])  # query
k = np.array([1.0, 1.0, 0.0, 0.0])  # key

score = attention_score(q, k)
assert score is not None, "Реализуй функцию"
assert np.isclose(score, 1.0 / np.sqrt(4)), f"Expected {1.0/np.sqrt(4):.4f}, got {score}"
print("  ✅ Exercise 2 passed!")

# ─────────────────────────────────────────────────
# Exercise 3: L2 Norm и Regularization
# ─────────────────────────────────────────────────
print("\n[Exercise 3] L2 Regularization")

def l2_loss(weights: list[np.ndarray], lambda_: float) -> float:
    """
    Вычисли L2 regularization penalty для всех весов.
    L2 = lambda * sum(||w||² для каждого слоя)

    Это добавляется к основному loss чтобы предотвратить overfitting.
    """
    # TODO: реализуй (hint: используй np.linalg.norm)
    return None

W1 = np.array([[1.0, 2.0], [3.0, 4.0]])
W2 = np.array([[0.0, 1.0]])

penalty = l2_loss([W1, W2], lambda_=0.01)
expected = 0.01 * (np.sum(W1**2) + np.sum(W2**2))
assert penalty is not None, "Реализуй функцию"
assert np.isclose(penalty, expected), f"Expected {expected:.4f}, got {penalty}"
print("  ✅ Exercise 3 passed!")

# ─────────────────────────────────────────────────
# Exercise 4: Softmax (нужен для Attention)
# ─────────────────────────────────────────────────
print("\n[Exercise 4] Softmax")

def softmax(x: np.ndarray) -> np.ndarray:
    """
    softmax(x)ᵢ = exp(xᵢ) / Σ exp(xⱼ)

    Превращает вектор в вероятности (сумма = 1).
    Используется везде: attention weights, output probabilities.

    Hint: для численной стабильности вычитай max(x) перед exp.
    """
    # TODO: реализуй
    return None

scores = np.array([2.0, 1.0, 0.1])
probs = softmax(scores)

assert probs is not None, "Реализуй функцию"
assert np.isclose(probs.sum(), 1.0), f"Сумма должна быть 1.0, got {probs.sum()}"
assert probs[0] > probs[1] > probs[2], "Порядок вероятностей должен совпадать"
print("  ✅ Exercise 4 passed!")
print(f"  Scores: {scores} → Probs: {probs.round(3)}")

print("\n" + "=" * 50)
print("Math exercises done!")
print("=" * 50)
