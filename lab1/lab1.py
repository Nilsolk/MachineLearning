import pandas as pd

pd.set_option("display.precision", 2)
data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

def age_category(age):
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3
    return None


data['Age_category'] = data['Age'].apply(age_category)

# 1. Сколько мужчин / женщин было на борту?
men_count = data[data.Sex == 'male'].shape[0]
women_count = data[data.Sex == 'female'].shape[0]
print(f'Мужчин: {men_count}, Женщин: {women_count}')
# data.Sex.value_counts()

# 2. Распределение Pclass. Для мужчин и женщин отдельно.
men_2class = data[(data.Sex == 'male') & (data.Pclass == 2)].shape[0]
women_2class = data[(data.Sex == 'female') & (data.Pclass == 2)].shape[0]
print(f'Мужчин: {men_2class}, Женщин : {women_2class}, Всего: {men_2class + women_2class}')

# 3. Медиана и стандартное отклонение Fare
fare_median = data.Fare.median()
fare_std = data.Fare.std()
print(f'Медиана: {fare_median:.2f},отклонение: {fare_std:.2f}')

# 4. Средний возраст выживших выше, чем умерших?
survived_mean_age = data[data.Survived == 1].Age.mean()
died_mean_age = data[data.Survived == 0].Age.mean()
print(f'Средний возраст выживших: {survived_mean_age:.2f}, умерших: {died_mean_age:.2f}')


# 5. Пассажиры моложе 30 выжили чаще, чем тому кому больше 60?
young = data[data.Age < 30].Survived.mean()
old = data[data.Age > 60].Survived.mean()
print(f'Выживаемость <30: {young:.3f}, >60: {old:.3f}')

# 6. Женщины выживали чаще мужчин?
men = data[data.Sex == 'male'].Survived.mean()
women = data[data.Sex == 'female'].Survived.mean()
print(f'Выживаемость мужчин: {men:.3f}, женщин: {women:.3f}')

# 7. Самое популярное мужское имя
male_names = data[data.Sex == 'male'].Name.str.split().str[2]
print(male_names.value_counts().head(5))

# 8. Средний возраст мужчин / женщин в зависимости от Pclass
print(data.groupby(['Pclass', 'Sex']).Age.mean())
