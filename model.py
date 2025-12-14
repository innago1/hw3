import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import GradientBoostingClassifier
from pickle import dump, load


def open_data(path="data/data.adult.csv"):
    """ reads df from given path """
    df_dirty = pd.read_csv(path, na_values='?')
    df = df_dirty.dropna()

    return df   


from sklearn.preprocessing import StandardScaler
import pandas as pd

def preprocess_data(df: pd.DataFrame):
    
    
    #Обработка целевой переменной (income)
    income = df['>50K,<=50K']
    df.drop(['>50K,<=50K'], axis=1, inplace=True)
    income_bin = income.map({'>50K': 1, '<=50K': 0})
    y = income_bin
    
    numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = ['workclass', 'education', 'marital-status', 
                            'occupation', 'relationship', 'race', 'sex'] 
    
    #Масштабирование числовых признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[numeric_columns])
    X_scaled_df = pd.DataFrame(X_scaled, columns=numeric_columns, index=df.index) 
    
    # One-Hot Encoding категориальных признаков
    X_categorical = df[categorical_features]
    df_encoded = pd.get_dummies(X_categorical, columns=categorical_features, drop_first=False)
    
    X_combined = pd.concat([X_scaled_df, df_encoded], axis=1)
    common_idx = X_combined.index.intersection(y.index)
    X_combined = X_combined.loc[common_idx]
    y = y.loc[common_idx]
    
    
    return X_combined, y, scaler


def fit_and_save_model(X_combined: pd.DataFrame, y: pd.DataFrame,
                       path="data/model_weights.mw",
                       metric='roc_auc_score'):
    # GB
    model = GradientBoostingClassifier(**{'criterion': 'friedman_mse', 'max_features': None}, random_state=42)
    model.fit(X_combined, y)
    y_pred_proba_model = model.predict_proba(X_combined)[:, 1]
    print(f'{metric.title()}: {round(roc_auc_score(y, y_pred_proba_model), 3)}')

    dump_model(model)
    save_importances(model, X_combined.columns)


def dump_model(model, path="data/model_weights.mw"):
    """ saves model as pickle file """

    with open(path, "wb") as file:
        dump(model, file)

    print(f'Model was saved to {path}')


def save_importances(model, feature_names, path='data/importances.csv'):
    """ saves sorted feature weights as df """

    importances = pd.DataFrame({'Признак': feature_names, 'Вес': model.feature_importances_})
    importances.sort_values(by='Вес', key=abs, ascending=False, inplace=True)

    importances.to_csv(path, index=False)
    print(f'Importances were saved to {path}')


def load_model(path="data/model_weights.mw"):
    """ load model from saved weights """

    with open(path, "rb") as file:
            model = load(file)

    return model


def get_importances(top_n=5, importance='most', path='data/importances.csv'):
    """ returns top n most important or least important weights """

    importances = pd.read_csv(path, encoding='utf-8')
    if importance == 'most':
        return importances.head(top_n)
    else:
        return importances.tail(top_n).iloc[::-1]


def predict_on_input(df: pd.DataFrame):
    """ loads model and returns prediction and probability """

    model = load_model()
    pred = model.predict(df)[0]
    proba = model.predict_proba(df)

    return pred, proba


if __name__ == "__main__":
    df = open_data()
    X_combined, y, scaler = preprocess_data(df)
    fit_and_save_model(X_combined, y)