import time
import streamlit as st
import pandas as pd
from model import open_data, preprocess_data, get_importances, predict_on_input
from PIL import Image


MODEL_FEATURE_NAMES = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss',
       'hours-per-week', 'workclass_Federal-gov', 'workclass_Local-gov',
       'workclass_Private', 'workclass_Self-emp-inc',
       'workclass_Self-emp-not-inc', 'workclass_State-gov',
       'workclass_Without-pay', 'education_10th', 'education_11th',
       'education_12th', 'education_1st-4th', 'education_5th-6th',
       'education_7th-8th', 'education_9th', 'education_Assoc-acdm',
       'education_Assoc-voc', 'education_Bachelors', 'education_Doctorate',
       'education_HS-grad', 'education_Masters', 'education_Preschool',
       'education_Prof-school', 'education_Some-college',
       'marital-status_Divorced', 'marital-status_Married-AF-spouse',
       'marital-status_Married-civ-spouse',
       'marital-status_Married-spouse-absent', 'marital-status_Never-married',
       'marital-status_Separated', 'marital-status_Widowed',
       'occupation_Adm-clerical', 'occupation_Armed-Forces',
       'occupation_Craft-repair', 'occupation_Exec-managerial',
       'occupation_Farming-fishing', 'occupation_Handlers-cleaners',
       'occupation_Machine-op-inspct', 'occupation_Other-service',
       'occupation_Priv-house-serv', 'occupation_Prof-specialty',
       'occupation_Protective-serv', 'occupation_Sales',
       'occupation_Tech-support', 'occupation_Transport-moving',
       'relationship_Husband', 'relationship_Not-in-family',
       'relationship_Other-relative', 'relationship_Own-child',
       'relationship_Unmarried', 'relationship_Wife',
       'race_Amer-Indian-Eskimo', 'race_Asian-Pac-Islander', 'race_Black',
       'race_Other', 'race_White', 'sex_Female', 'sex_Male']

NUMERIC_FEATURES = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss',
       'hours-per-week']
CATEGORICAL_FEATURES = ['workclass', 'education', 'marital-status', 'occupation', 'relationship', 'race', 'sex']


def preload_content():
    """ preload content used in web app """

    _, _, scaler = preprocess_data(open_data('data/data.adult.csv'))

    salary = Image.open('data/salary.jpg')
    

    #return plane, age, cat, dist, delays, scores
    return salary, scaler


def highlight_weighs(s):
    """ generate colors to highlight weights """

    return ['background-color: #E6F6E4']*len(s) if s['Вес'] > 0 else ['background-color: #F6EBE4']*len(s)


def pack_input(age, fnlwgt, education_num, capital_gain, capital_loss, hours_per_week):

    """ translate input values to pass to model """

    data = {'Age': age,
            'Final weight': fnlwgt,
            'education-num': education_num,
            'capital-gain': capital_gain,
            'capital-loss': capital_loss,
            'hours-per-week': hours_per_week}

    return pd.DataFrame(data, index=[0])


def render_page(scaler, salary):
    """ creates app page with tabs """

    st.title('Зарплата больше или меньше $50k?')
    st.subheader('Предсказываем вероятность получения высокого (или не очень высокого) уровня зарплаты на основе введенных данных')
    st.write('Модель обучена на данных ~15 тысяч человек')
    st.image(salary)

    workclass_options = ['Private', 'Self-emp-not-inc', 'Local-gov', 'State-gov', 'Self-emp-inc', 'Federal-gov', 'Without-pay']
    education_options = ['HS-grad', 'Some-college', 'Bachelors', 'Assoc-acdm', '11th', '12th', 'Doctorate', '1st-4th', '5th-6th', '10th', '7th-8th', 'Masters', '9th', 'Assoc-voc', 'Prof-school', 'Preschool']
    marital_status_options = ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated', 'Widowed', 'Married-spouse-absent', 'Married-AF-spouse']
    occupation_options = ['Prof-specialty', 'Craft-repair', 'Exec-managerial', 'Adm-clerical', 'Sales', 'Other-service', 'Machine-op-inspct', 'Transport-moving', 'Handlers-cleaners', 'Farming-fishing', 'Tech-support', 'Protective-serv', 'Priv-house-serv', 'Armed-Forces']
    relationship_options = ['Husband', 'Not-in-family', 'Own-child', 'Unmarried', 'Wife', 'Other-relative']
    race_options = ['White', 'Black', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other']
    sex_options = ['Male', 'Female']

    st.write('### Введите числовые данные')
    st.info('Поля принимают числовые значения')
    
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.number_input('Возраст (age)', min_value=16, max_value=100, value=35)
        capital_gain = st.number_input('Прирост капитала (capital-gain)', min_value=0, max_value=100000, value=0)
    with col2:
        fnlwgt = st.number_input('Финальный вес (fnlwgt)', min_value=10000, max_value=1500000, value=190000)
        capital_loss = st.number_input('Потери капитала (capital-loss)', min_value=0, max_value=5000, value=0)
    with col3:
        education_num = st.number_input('Кол-во лет образования (education-num)', min_value=0, max_value=16, value=10)
        hours_per_week = st.number_input('Рабочие часы в неделю (hours-per-week)', min_value=0, max_value=99, value=40)

    st.markdown('---')
    st.write('### 💬 Категориальные признаки')

    col4, col5, col6 = st.columns(3)
    with col4:
        workclass = st.selectbox('Класс работы (workclass)', workclass_options)
        marital_status = st.selectbox('Семейное положение (marital-status)', marital_status_options)
        occupation = st.selectbox('Род занятий (occupation)', occupation_options)
    with col5:
        education = st.selectbox('Образование (education)', education_options)
        relationship = st.selectbox('Отношения (relationship)', relationship_options)
    with col6:
        race = st.selectbox('Раса (race)', race_options)
        sex = st.selectbox('Пол (sex)', sex_options)
    
    #предсказание
    st.markdown('---')
    col_pred, _, _ = st.columns(3)
    
    if col_pred.button('Предсказать доход'):
        with st.spinner('Анализируем данные...'):
            time.sleep(0.5)

            #Сбор данных в df
            raw_data = {
                'age': age, 'workclass': workclass, 'fnlwgt': fnlwgt, 'education': education, 
                'education-num': education_num, 'marital-status': marital_status,
                'occupation': occupation, 'relationship': relationship,
                'race': race, 'sex': sex,
                'capital-gain': capital_gain, 'capital-loss': capital_loss, 
                'hours-per-week': hours_per_week                             
            }
            input_df = pd.DataFrame([raw_data])
            
            #Предобработка и выравнивание
            final_input = preprocess_input(input_df, scaler, MODEL_FEATURE_NAMES)

            #предсказание
            pred, proba = predict_on_input(final_input)

            #Вывод результата
            if pred == 1:
                st.success('**Прогноз: Доход больше $50k в год!** :chart_with_upwards_trend:')
                with st.expander('Подробнее'):
                    st.write(f'Вероятность дохода **выше $50k**: **`{round(proba[0][1]*100, 2)}%`**')
            elif pred == 0:
                st.error('**Прогноз: Доход меньше или равен $50k в год.** :chart_with_downwards_trend:')
                with st.expander('Подробнее'):
                    st.write(f'Вероятность дохода **ниже $50k**: **`{round(proba[0][0]*100, 2)}%`**')
            else:
                st.error('Произошла ошибка при выполнении предсказания.')



def preprocess_input(input_df: pd.DataFrame, scaler, feature_names_at_fit: list) -> pd.DataFrame:
    """
    Усиленная версия функции: гарантирует правильный порядок и наличие всех признаков.
    """
    
    #Масштабирование числовых признаков
    input_numeric = input_df[NUMERIC_FEATURES]
    scaled_numeric_array = scaler.transform(input_numeric)
    
    scaled_numeric = pd.DataFrame(
        scaled_numeric_array, 
        columns=NUMERIC_FEATURES,
        index=input_df.index
    )
    
    #Кодирование категориальных признаков
    input_categorical = input_df[CATEGORICAL_FEATURES]
    encoded_categorical = pd.get_dummies(input_categorical, columns=CATEGORICAL_FEATURES)
    
    combined_input = pd.concat([scaled_numeric, encoded_categorical], axis=1)

    # Выравниваем по полному списку
    final_input = combined_input.reindex(columns=feature_names_at_fit, fill_value=0)
    
    print(final_input.columns)

    return final_input


def load_page():
    """ loads main page """

    salary, scaler = preload_content()

    st.set_page_config(layout="wide",
                       page_title="Зарплата",
                       page_icon=':money_with_wings:')

    render_page(scaler, salary)


if __name__ == "__main__":
    load_page()