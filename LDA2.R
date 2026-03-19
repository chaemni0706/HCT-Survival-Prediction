# 필요한 라이브러리 로드
library(MASS)

# 데이터 로드 (train.csv 파일 경로 확인 필요)
data <- read.csv("train.csv")

# 데이터 확인
str(data)

# NA 값 제거 (필요 시 적용)
data <- na.omit(data)

# efs를 factor로 변환 (LDA는 범주형 종속 변수가 필요)
data$efs <- as.factor(data$efs)

# 데이터 분할 (학습용 80%, 테스트용 20%)
set.seed(123)  # 재현성을 위해 시드 설정
train_indices <- sample(1:nrow(data), size = 0.8 * nrow(data))
train_data <- data[train_indices, ]
test_data <- data[-train_indices, ]

# LDA 모델 생성
lda_model <- lda(efs ~ ., data = train_data)

# LDA 모델 요약 출력
print(lda_model)

# 테스트 데이터에 대해 예측
lda_pred <- predict(lda_model, test_data)

# 예측 결과와 실제 값을 비교하여 혼동 행렬 생성
conf_matrix <- table(Predicted = lda_pred$class, Actual = test_data$efs)
print(conf_matrix)

# 정확도 계산
accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)
cat("Accuracy:", accuracy)

# 하이퍼파라미터 튜닝
# LDA는 일반적으로 명시적인 하이퍼파라미터가 없지만, 변수 선택이나 PCA와 같은 사전 처리로 모델 성능을 최적화할 수 있음.
# 예를 들어, 변수 선택을 위한 단계 추가:

# 변수 중요도 평가를 위한 상관 분석
data_corr <- cor(train_data[ , sapply(train_data, is.numeric)])
print(data_corr)

# PCA를 사용한 차원 축소 (필요 시 적용)
library(caret)
preproc <- preProcess(train_data[ , -which(names(train_data) == "efs")], method = "pca", pcaComp = 5)
train_data_pca <- predict(preproc, train_data)
test_data_pca <- predict(preproc, test_data)

# PCA를 적용한 데이터로 LDA 모델 생성
lda_model_pca <- lda(efs ~ ., data = cbind(train_data_pca, efs = train_data$efs))

# PCA 기반 모델 평가
lda_pred_pca <- predict(lda_model_pca, cbind(test_data_pca, efs = test_data$efs))
conf_matrix_pca <- table(Predicted = lda_pred_pca$class, Actual = test_data$efs)
print(conf_matrix_pca)

# 정확도 계산 (PCA 기반 모델)
accuracy_pca <- sum(diag(conf_matrix_pca)) / sum(conf_matrix_pca)
cat("PCA-Based Accuracy:", accuracy_pca)
