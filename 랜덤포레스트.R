# 필요한 라이브러리 로드
library(caret)
library(ranger)
library(PRROC)
library(pROC)  

# 데이터 로드
data <- read.csv("train.csv")

# 타겟 변수(factor로 변환) 및 클래스 레벨 수정
data$efs <- as.factor(data$efs)
levels(data$efs) <- c("Class0", "Class1")  # 클래스 이름을 유효한 R 변수명으로 변경
print(levels(data$efs))  # 변경된 레벨 확인

# 데이터 분할: 80% 학습 데이터, 20% 테스트 데이터
set.seed(42)
train_index <- createDataPartition(data$efs, p = 0.8, list = FALSE)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

# 하이퍼파라미터 튜닝 그리드 설정
tune_grid_ranger <- expand.grid(
  mtry = c(2, 4, 6, 8, 10),          # 변수 수 조정
  splitrule = c("gini"),             # 분할 기준 설정
  min.node.size = c(1, 5, 10, 20)    # 노드 크기
)

# 교차 검증 설정 (이중분류를 위한 평가 지표 사용)
control_ranger <- trainControl(
  method = "cv",                     # 3-fold 교차 검증
  number = 3,
  verboseIter = TRUE,
  classProbs = TRUE,                 # 확률 예측 활성화
  summaryFunction = twoClassSummary  # ROC-AUC를 포함한 이중분류 평가 지표
)

# 모델 학습
set.seed(42)
ranger_tuned <- train(
  efs ~ ., 
  data = train_data, 
  method = "ranger", 
  tuneGrid = tune_grid_ranger,
  trControl = control_ranger,
  metric = "error",                    # ROC-AUC 기준으로 최적 모델 선택
  num.trees = 200                    # 트리 개수 설정
)

# 최적 하이퍼파라미터 확인
print("Best Tuning Parameters")
print(ranger_tuned$bestTune)

# 테스트 데이터에서 확률 예측
test_prob <- predict(ranger_tuned, test_data, type = "prob")

# 혼동 행렬 출력 (클래스 예측)
test_pred <- predict(ranger_tuned, test_data)
confusion <- confusionMatrix(test_pred, test_data$efs, positive = "Class1")
print(confusion)

# PR Curve 계산 및 시각화 (Positive 클래스 확률 사용)
pr <- pr.curve(
  scores.class0 = test_prob[, "Class1"],  # Positive 클래스의 확률값
  weights.class0 = as.numeric(test_data$efs == "Class1"),  # Positive 클래스는 1, Negative는 0
  curve = TRUE
)
plot(pr)  # PR Curve 출력

# ROC 커브 계산 및 시각화
roc_curve <- roc(test_data$efs, test_prob[, "Class1"], levels = c("Class0", "Class1"), direction = "<")
auc_value <- auc(roc_curve)
cat("\nAUC 값: ", auc_value, "\n")

# ROC 커브 시각화
plot(roc_curve, main = "ROC Curve for Random Forest ntree = 200 Model", col = "blue", lwd = 2)
legend("bottomright", legend = sprintf("AUC = %.4f", auc_value), col = "blue", lwd = 2)

# 학습 데이터와 테스트 데이터 정확도 비교
train_pred <- predict(ranger_tuned, train_data)
train_confusion <- confusionMatrix(train_pred, train_data$efs, positive = "Class1")

cat("\nTrain Data Accuracy:", train_confusion$overall['Accuracy'])
cat("\nTest Data Accuracy:", confusion$overall['Accuracy'])

# 과적합 여부 확인
if ((train_confusion$overall['Accuracy'] - confusion$overall['Accuracy']) > 0.1) {
  cat("\nPotential Overfitting Detected: Train accuracy is significantly higher than test accuracy.")
} else {
  cat("\nNo significant overfitting detected.")
}
