import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score

# --- КРОК 1: ПІДГОТОВКА ТА АНАЛІЗ ДАНИХ ---
df = pd.read_csv('Yeast.csv', sep=',')

print("--- АНАЛІЗ ДАНИХ ДО ОБРОБКИ ---")
print(f"Загальна кількість рядків у файлі: {len(df)}")

# АНАЛІЗ ПРОПУЩЕНИХ ЗНАЧЕНЬ
print("\nАналіз повноти даних по стовпцях:")

# Створюємо зведену таблицю
missing_data = pd.DataFrame({
    'Пропущено (шт)': df.isnull().sum(),
    'Заповнено (%)': (df.count() / len(df) * 100).round(2)
})

print(missing_data)
df = df.dropna().drop_duplicates()
print(f"\nКількість рядків після видалення NaN та дублікатів: {len(df)}")

# Кодуємо назви класів у числа
le = LabelEncoder()
df['name_encoded'] = le.fit_transform(df['name'])

print("\nСтатистика числових даних:")
print(df.describe())

print("\nПерші 5 рядків готового датасету:")
print(df.head())

# Рахуємо кількість екземплярів у кожному класі 
print("\nСпіввідношення класів у датасеті:")
print(df['name'].value_counts())

# --- КРОК 2: ВІЗУАЛІЗАЦІЯ  ---
features = ['mcg', 'gvh', 'alm', 'mit', 'erl', 'pox', 'vac', 'nuc']

g = sns.pairplot(df[features + ['name']], hue='name', diag_kind='hist', plot_kws={'alpha': 0.5}, height=1.5)

plt.suptitle("Матриця графіків розсіювання (всі 8 ознак)", y=1.02)
plt.subplots_adjust(bottom=0.1, left=0.05, top=0.95) 
plt.show()

# --- КРОКИ 3:НАВЧАННЯ ---
X = df[features]
y = df['name_encoded']
# Ділимо 80% навчання / 20% тест
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- КРОК 4: МАСШТАБУВАННЯ ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# Створюємо списки для збереження результатів
k_values = range(1, 40) 
accuracies = []

for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X_train, y_train) 
    y_pred = knn_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

best_acc = max(accuracies)
best_k = k_values[accuracies.index(best_acc)]

print(f"\nРезультат підбору K: Найкраща точність = {best_acc:.4f} при k = {best_k}")

# --- КРОК 5: ПОРІВНЯННЯ ВСІХ МЕТОДІВ ---

models = {
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=best_k),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "SVM (Support Vector Machines)": SVC(kernel='rbf', probability=True),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=3, random_state=42),
    "Naive Bayes": GaussianNB(),
    "Linear Discriminant Analysis": LinearDiscriminantAnalysis()
}
results_name = []
results_acc = []
trained_models = {} 

print("\n" + "═"*60)
print(f"{'ПОРІВНЯННЯ ВСІХ МЕТОДІВ КЛАСИФІКАЦІЇ':^60}")
print("═"*60)

# ЦИКЛ. Бере кожну модель зі списку по черзі
for name, m in models.items():
    m.fit(X_train, y_train)           
    acc = m.score(X_test, y_test)     
    results_name.append(name)
    results_acc.append(acc)
    trained_models[name] = m         
    
    print(f"║ {name:<35} │  {acc:.2f}  ║")

print("═"*60)

best_model = trained_models["K-Nearest Neighbors"]
y_pred_knn = best_model.predict(X_test)

warnings.filterwarnings('ignore') 

# Отримуємо прогнози
y_pred_knn = models["K-Nearest Neighbors"].predict(X_test)

# Вивід детального звіту для KNN
print("\n" + "┌" + "─"*53 + "┐")
print(f"│{'ДЕТАЛЬНИЙ ЗВІТ ДЛЯ KNN':^53}│")
print("└" + "─"*53 + "┘")
print(classification_report(y_test, y_pred_knn, target_names=le.classes_, zero_division=0))

# --- КРОКИ 6: МАТРИЦЯ ПЛУТАНИНИ ---
ConfusionMatrixDisplay.from_estimator(models["K-Nearest Neighbors"], X_test, y_test, display_labels=le.classes_, cmap='Blues')
plt.title("Матриця плутанини")
plt.xticks(rotation=45)
plt.show()

# --- КРОК 10: ПОВНА ВЕРЕФІКАЦІЯ ЗА УМОВОЮ ---

def my_euclidean_distance(row1, row2):
    """Власна функція розрахунку евклідової відстані"""
    return np.sqrt(np.sum((row1 - row2)**2))

print("\n" + "═"*70)
print(f"{'АНАЛІЗ НАЙБЛИЖЧИХ СУСІДІВ ДЛЯ КОЖНОГО КЛАСУ':^70}")
print("═"*70)

unique_classes = np.unique(y_test)
comparison_results = []

for cls in unique_classes:
    cls_name = le.inverse_transform([cls])[0]
    indices = np.where(y_test == cls)[0]
    samples_to_check = indices[:3]
    
    print(f"\nКлас: {cls_name}")
    print("-" * 30)
    
    for idx in samples_to_check:
        test_sample = X_test[idx]
        true_label = cls_name
        
        # Шукаємо найближчого сусіда у всьому навчальному наборі
        distances = [my_euclidean_distance(test_sample, train_sample) for train_sample in X_train]
        nearest_idx = np.argmin(distances)
        neighbor_label = le.inverse_transform([y_train.iloc[nearest_idx]])[0]
        
        is_correct = (true_label == neighbor_label)
        comparison_results.append(is_correct)
        
        status = "✅ ЗБІГАЄТЬСЯ" if is_correct else "❌ НЕ ЗБІГАЄТЬСЯ"
        print(f"  Об'єкт тест-набору -> Сусід-навчання: {neighbor_label} | {status}")

# Розрахунок локальної ефективності для висновку
accuracy_manual = sum(comparison_results) / len(comparison_results) * 100