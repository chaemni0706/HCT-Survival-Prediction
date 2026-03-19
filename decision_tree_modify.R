# 필요한 라이브러리 로드
library(rpart)
library(rpart.plot)
library(ggplot2)
library(caret)
library(dplyr)

# 데이터 로드
train_data <- read.csv("train.csv")

# 데이터 확인 및 전처리
print("데이터 요약:")
str(train_data)

# 결측치 확인 및 제거
if (anyNA(train_data)) {
  print("결측치가 발견되었습니다. 제거 중...")
  train_data <- na.omit(train_data)
}

# 변수 형식 확인 및 변환
print("변수 형식 변환:")
train_data <- train_data %>%
  mutate(across(where(is.character), as.factor))  # 문자형 변수를 팩터로 변환
train_data$efs <- as.factor(train_data$efs)  # 타겟 변수를 팩터로 변환

# 데이터 요약 확인
print("변환 후 데이터 요약:")
str(train_data)

# 데이터 분할: 훈련 세트와 테스트 세트
set.seed(123)
train_index <- createDataPartition(train_data$efs, p = 0.8, list = FALSE)
train_set <- train_data[train_index, ]
test_set <- train_data[-train_index, ]

# 데이터 크기 확인
print("훈련 데이터셋 크기:")
print(dim(train_set))
print("테스트 데이터셋 크기:")
print(dim(test_set))

# 의사결정나무 모델 튜닝
set.seed(123)
tryCatch({
  tuned_tree <- train(
    efs ~ ., 
    data = train_set,
    method = "rpart",
    trControl = trainControl(
      method = "cv",
      number = 5,
      allowParallel = FALSE  # 병렬 처리 비활성화
    ),
    tuneGrid = expand.grid(cp = seq(0.005, 0.02, by = 0.005))  # cp 값을 간소화
  )
  print("모델 튜닝 성공!")
}, error = function(e) {
  print("모델 튜닝 중 오류 발생:")
  print(e)
  stop("튜닝 실패로 인해 프로세스 종료")
})

# 최적의 cp 값 출력
print("최적의 cp 값:")
print(tuned_tree$bestTune)

# 최적 모델로 예측
predictions <- predict(tuned_tree, newdata = test_set)

# 혼동 행렬 및 정확도 계산
conf_matrix <- confusionMatrix(predictions, test_set$efs)
accuracy <- conf_matrix$overall['Accuracy'] * 100

# 정확도 출력
print(paste("Tuned Model Accuracy:", round(accuracy, 2), "%"))

# 의사결정나무 모델 생성
decision_tree_model <- rpart(efs ~ ., data = train_data, method = "class")

# 모델 시각화
rpart.plot(decision_tree_model)

# 정확도를 막대그래프로 시각화
accuracy_df <- data.frame(Metric = "Accuracy", Value = accuracy)

ggplot(accuracy_df, aes(x = Metric, y = Value)) +
  geom_bar(stat = "identity", fill = "skyblue") +
  geom_text(aes(label = paste0(round(Value, 2), "%")), vjust = -0.5, size = 5) +
  ylim(0, 100) +
  ggtitle("Tuned Decision Tree Model Accuracy") +
  xlab("") +
  ylab("Accuracy (%)") +
  theme_minimal()
