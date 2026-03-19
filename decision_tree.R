# 필요한 라이브러리 로드
library(rpart)
library(rpart.plot)
library(ggplot2)

# 데이터 로드
train_data <- read.csv("train.csv")

# 데이터 살펴보기
str(train_data)

# 의사결정나무 모델 생성
set.seed(123)  # 재현성을 위해 시드 설정
decision_tree_model <- rpart(efs ~ ., data = train_data, method = "class")

# 모델 시각화
rpart.plot(decision_tree_model)

# 데이터 분할: 훈련 세트와 테스트 세트
set.seed(123)
train_index <- sample(1:nrow(train_data), 0.8 * nrow(train_data))
train_set <- train_data[train_index, ]
test_set <- train_data[-train_index, ]

# 의사결정나무로 예측
tree_model <- rpart(efs ~ ., data = train_set, method = "class")
predictions <- predict(tree_model, test_set, type = "class")

# 정확도 계산
accuracy <- sum(predictions == test_set$efs) / nrow(test_set)
accuracy_percentage <- accuracy * 100

# 정확도 출력
print(paste("Model Accuracy:", round(accuracy_percentage, 2), "%"))

# 정확도를 막대그래프로 시각화
accuracy_df <- data.frame(Metric = "Accuracy", Value = accuracy_percentage)

ggplot(accuracy_df, aes(x = Metric, y = Value)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  geom_text(aes(label = paste0(round(Value, 2), "%")), vjust = -0.5, size = 5) +
  ylim(0, 100) +
  ggtitle("Decision Tree Model Accuracy") +
  xlab("") +
  ylab("Accuracy (%)") +
  theme_minimal()
