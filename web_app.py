import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Настройка страницы
st.set_page_config(page_title="Диагностика ССЗ", page_icon="🫀", layout="centered")

st.title("🫀 Интеллектуальная система диагностики ССЗ")
st.write("Прототип системы на основе алгоритмов машинного обучения (Random Forest)")

# Функция для загрузки данных и обучения модели (кэшируется, чтобы не обучать каждый раз заново)
@st.cache_resource
def load_and_train():
    try:
        df = pd.read_csv("dataset.csv")
        X = df[['Age', 'MaxHR', 'SystolicBP']]
        y = df['HeartDisease']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        acc = accuracy_score(y_test, model.predict(X_test))
        return model, acc
    except Exception as e:
        return None, str(e)

# Блок загрузки модели
with st.spinner("Загрузка модели и анализ датасета..."):
    model, acc = load_and_train()

if model is None:
    st.error(f"Ошибка загрузки данных. Убедитесь, что файл dataset.csv лежит в той же папке. Текст ошибки: {acc}")
else:
    st.success(f"✅ Модель успешно обучена! Точность на тестовой выборке: {acc*100:.1f}%")
    
    # Блок ввода данных
    st.subheader("Введите клинические показатели пациента:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Возраст (Age):", min_value=20, max_value=100, value=55)
    with col2:
        maxhr = st.number_input("Макс. пульс (MaxHR):", min_value=60, max_value=220, value=150)
    with col3:
        sysbp = st.number_input("Систол. давление (SystolicBP):", min_value=80, max_value=250, value=120)

    st.markdown("---")
    
    # Блок предсказания
    if st.button("🔍 Поставить диагноз", type="primary", use_container_width=True):
        input_data = pd.DataFrame([[age, maxhr, sysbp]], columns=['Age', 'MaxHR', 'SystolicBP'])
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1] * 100
        
        if pred == 1:
            st.error(f"### ⚠️ ВЫСОКИЙ РИСК ССЗ\n**Вероятность:** {prob:.1f}%")
            st.write("Рекомендовано: углубленное обследование у кардиолога, ЭКГ, анализ липидного профиля.")
        else:
            st.success(f"### ✅ НИЗКИЙ РИСК ССЗ\n**Вероятность:** {prob:.1f}%")
            st.write("Рекомендовано: плановый профилактический осмотр, поддержание здорового образа жизни.")

    # Блок с информацией (для красоты)
    st.markdown("---")
    with st.expander("ℹ️ О системе"):
        st.write("""
        Данная система является прототипом интеллектуальной медицинской системы поддержки принятия врачебных решений. 
        В основе лежит модель случайного леса (Random Forest), обученная на наборе данных Heart Disease Dataset (40 000 записей). 
        Система анализирует такие показатели, как возраст, максимальная частота сердечных сокращений и систолическое давление.
        """)