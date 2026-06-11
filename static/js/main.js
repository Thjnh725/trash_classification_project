/* ================================================================
   TRASH.AI - DYNAMIC FRONTEND CONTROLLER (VANILLA JS)
   ================================================================ */

document.addEventListener('DOMContentLoaded', () => {
    // ------------------------------------------------------------
    // DOM SELECTION
    // ------------------------------------------------------------
    const tabBtns = document.querySelectorAll('.tab-btn');
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const cameraInput = document.getElementById('camera-input');
    const btnUpload = document.getElementById('btn-upload');
    const btnCamera = document.getElementById('btn-camera');
    const uploadPrompt = document.getElementById('upload-prompt');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const removeImgBtn = document.getElementById('remove-img-btn');
    const classifyBtn = document.getElementById('classify-btn');
    
    const welcomeState = document.getElementById('welcome-state');
    const loadingState = document.getElementById('loading-state');
    const resultSingle = document.getElementById('result-single');
    const resultCompare = document.getElementById('result-compare');
    
    // Single result elements
    const winnerClassName = document.getElementById('winner-class-name');
    const winnerClassVn = document.getElementById('winner-class-vn');
    const winnerConfidence = document.getElementById('winner-confidence');
    const infoModelName = document.getElementById('info-model-name');
    const infoSpeed = document.getElementById('info-speed');
    const recyclableBox = document.getElementById('recyclable-box');
    const adviceMainIcon = document.getElementById('advice-main-icon');
    const adviceText = document.getElementById('advice-text');
    const descriptionText = document.getElementById('description-text');
    const chartBars = document.getElementById('chart-bars');
    
    // Comparison mode elements
    const compareKnnBasicSpeed = document.getElementById('compare-knn-basic-speed');
    const compareKnnBasicClass = document.getElementById('compare-knn-basic-class');
    const compareKnnBasicVn = document.getElementById('compare-knn-basic-vn');
    const compareKnnBasicConf = document.getElementById('compare-knn-basic-conf');
    const compareKnnBasicAdvice = document.getElementById('compare-knn-basic-advice');
    const compareKnnBasicBars = document.getElementById('compare-knn-basic-bars');
    
    const compareKnnAdvancedSpeed = document.getElementById('compare-knn-advanced-speed');
    const compareKnnAdvancedClass = document.getElementById('compare-knn-advanced-class');
    const compareKnnAdvancedVn = document.getElementById('compare-knn-advanced-vn');
    const compareKnnAdvancedConf = document.getElementById('compare-knn-advanced-conf');
    const compareKnnAdvancedAdvice = document.getElementById('compare-knn-advanced-advice');
    const compareKnnAdvancedBars = document.getElementById('compare-knn-advanced-bars');

    // ------------------------------------------------------------
    // APP STATE
    // ------------------------------------------------------------
    let activeModel = 'knn_basic'; // Default tab: knn_basic, knn_advanced, compare
    let selectedFile = null;

    // Vietnamese translation mapping for categories
    const categoryTranslations = {
        "cardboard": "Bìa các-tông",
        "e-waste": "Rác thải điện tử",
        "glass": "Chai lọ thủy tinh",
        "metal": "Kim loại (Lon, Sắt)",
        "organic": "Rác hữu cơ",
        "paper": "Giấy viết, báo cũ",
        "plastic": "Nhựa tái chế",
        "textile": "Vải vụn, quần áo cũ",
        "trash": "Rác không tái chế"
    };

    // ------------------------------------------------------------
    // TABS SWITCHING
    // ------------------------------------------------------------
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active classes
            tabBtns.forEach(b => b.classList.remove('active'));
            // Activate selected tab
            btn.classList.add('active');
            activeModel = btn.getAttribute('data-model');
            
            // Clean/Reset outputs to welcome state
            resetResultStates();
        });
    });

    function resetResultStates() {
        welcomeState.classList.remove('hidden');
        loadingState.classList.add('hidden');
        resultSingle.classList.add('hidden');
        resultCompare.classList.add('hidden');
    }

    // ------------------------------------------------------------
    // FILE HANDLERS (DRAG & DROP + INPUT SELECT)
    // ------------------------------------------------------------
    dropZone.addEventListener('click', (e) => {
        // Stop trigger if clicking the xmark button or specific action buttons
        if (e.target.closest('#remove-img-btn') || e.target.closest('#btn-upload') || e.target.closest('#btn-camera')) return;
        fileInput.click();
    });

    btnUpload.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    btnCamera.addEventListener('click', (e) => {
        e.stopPropagation();
        cameraInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    cameraInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Drag events
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Vui lòng chỉ tải lên tệp tin hình ảnh!');
            return;
        }

        selectedFile = file;

        // Render preview image
        const reader = new FileReader();
        reader.readAsDataURL(file);
        reader.onloadend = () => {
            imagePreview.src = reader.result;
            uploadPrompt.classList.add('hidden');
            previewContainer.classList.remove('hidden');

            // Activate button styling
            classifyBtn.classList.remove('disabled');
            classifyBtn.removeAttribute('disabled');

            // Reset classifications for the new image
            resetResultStates();
        };
    }

    removeImgBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        selectedFile = null;
        fileInput.value = '';
        cameraInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        uploadPrompt.classList.remove('hidden');

        // Disable classify button
        classifyBtn.classList.add('disabled');
        classifyBtn.setAttribute('disabled', 'true');

        resetResultStates();
    });

    // ------------------------------------------------------------
    // CALL PREDICTION BACKEND API
    // ------------------------------------------------------------
    classifyBtn.addEventListener('click', () => {
        if (!selectedFile) return;

        // 1. Show loading state
        welcomeState.classList.add('hidden');
        resultSingle.classList.add('hidden');
        resultCompare.classList.add('hidden');
        loadingState.classList.remove('hidden');

        // 2. Build FormData
        const formData = new FormData();
        formData.append('image', selectedFile);
        formData.append('model_type', activeModel);

        // 3. AJAX Fetch
        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) {
                throw new Error('Lỗi máy chủ trong quá trình phân tích hình ảnh');
            }
            return response.json();
        })
        .then(data => {
            loadingState.classList.add('hidden');

            if (data.error) {
                alert(data.error);
                welcomeState.classList.remove('hidden');
                return;
            }

            // 4. Render results based on active model layout
            if (activeModel === 'knn_basic' || activeModel === 'knn_advanced') {
                renderSingleResult(data[activeModel], activeModel);
            } else if (activeModel === 'compare') {
                renderCompareResult(data);
            }
        })
        .catch(err => {
            console.error(err);
            loadingState.classList.add('hidden');
            welcomeState.classList.remove('hidden');
            alert('Có lỗi xảy ra: ' + err.message);
        });
    });

    // ------------------------------------------------------------
    // RESULT RENDERING ENGINE (WITH MICRO-ANIMATIONS)
    // ------------------------------------------------------------
    function renderSingleResult(result, modelType) {
        resultSingle.classList.remove('hidden');

        // Text values
        winnerClassName.textContent = result.class;
        winnerClassVn.textContent = result.vn_name || categoryTranslations[result.class] || result.class;
        winnerConfidence.textContent = (result.confidence * 100).toFixed(1) + "%";

        // Badges
        if (modelType === 'knn_basic') {
            infoModelName.innerHTML = `<i class="fa-solid fa-shapes"></i> KNN Cơ Bản`;
            infoModelName.style.borderColor = 'hsla(20, 90%, 55%, 0.2)';
            infoModelName.style.color = 'var(--color-knn-basic)';
        } else {
            infoModelName.innerHTML = `<i class="fa-solid fa-network-wired"></i> KNN Nâng Cao`;
            infoModelName.style.borderColor = 'hsla(160, 90%, 40%, 0.2)';
            infoModelName.style.color = 'var(--color-knn-advanced)';
        }

        infoSpeed.innerHTML = `<i class="fa-solid fa-gauge-high"></i> ${result.time_ms} ms`;
        adviceText.textContent = result.advice || "Không tìm thấy hướng dẫn xử lý môi trường.";
        descriptionText.textContent = result.description || "Không có mô tả chi tiết vật liệu.";

        // Colors dynamic styling based on recyclability
        if (result.recyclable) {
            recyclableBox.style.background = 'hsla(142, 70%, 45%, 0.04)';
            recyclableBox.style.borderColor = 'hsla(142, 70%, 45%, 0.2)';
            adviceMainIcon.className = 'fa-solid fa-recycle';
            adviceMainIcon.parentElement.style.background = 'hsla(142, 70%, 45%, 0.15)';
            adviceMainIcon.parentElement.style.color = 'var(--color-primary)';
            winnerClassVn.style.color = 'var(--color-primary)';
        } else {
            recyclableBox.style.background = 'hsla(350, 80%, 50%, 0.04)';
            recyclableBox.style.borderColor = 'hsla(350, 80%, 50%, 0.2)';
            adviceMainIcon.className = 'fa-solid fa-trash-can';
            adviceMainIcon.parentElement.style.background = 'hsla(350, 80%, 50%, 0.15)';
            adviceMainIcon.parentElement.style.color = 'var(--color-danger)';
            winnerClassVn.style.color = 'var(--color-danger)';
        }

        // Draw animated probability bars
        chartBars.innerHTML = '';
        const sortedProbs = Object.entries(result.probabilities)
            .sort((a, b) => b[1] - a[1]);

        sortedProbs.forEach(([category, prob]) => {
            const vnName = categoryTranslations[category] || category;
            const percent = (prob * 100).toFixed(1);

            const barRow = document.createElement('div');
            barRow.className = 'bar-row';
            barRow.innerHTML = `
                <span class="bar-label" title="${vnName}">${vnName}</span>
                <div class="bar-outer">
                    <div class="bar-inner" style="width: 0%; background: ${result.recyclable ? 'var(--color-primary)' : 'var(--color-danger)'}; box-shadow: 0 0 10px ${result.recyclable ? 'var(--color-primary-glow)' : 'rgba(350, 80%, 50%, 0.35)'}"></div>
                </div>
                <span class="bar-value">${percent}%</span>
            `;

            chartBars.appendChild(barRow);

            // Trigger micro-animation for progress sliding after appending to DOM
            setTimeout(() => {
                const inner = barRow.querySelector('.bar-inner');
                if (inner) inner.style.width = `${percent}%`;
            }, 50);
        });
    }

    function renderCompareResult(data) {
        resultCompare.classList.remove('hidden');

        const knnBasic = data.knn_basic;
        const knnAdvanced = data.knn_advanced;

        // --------------------------------------------------------
        // 1. POPULATE KNN BASIC COLUMN
        // --------------------------------------------------------
        compareKnnBasicSpeed.innerHTML = `<i class="fa-solid fa-gauge-high"></i> ${knnBasic.time_ms} ms`;
        compareKnnBasicClass.textContent = knnBasic.class;
        compareKnnBasicVn.textContent = knnBasic.vn_name || categoryTranslations[knnBasic.class] || knnBasic.class;
        compareKnnBasicConf.textContent = (knnBasic.confidence * 100).toFixed(1) + "%";
        compareKnnBasicAdvice.textContent = knnBasic.advice || "Không tìm thấy chỉ dẫn.";

        if (knnBasic.recyclable) {
            compareKnnBasicVn.style.color = 'var(--color-primary)';
        } else {
            compareKnnBasicVn.style.color = 'var(--color-danger)';
        }

        compareKnnBasicBars.innerHTML = '';
        const sortedKnnBasicProbs = Object.entries(knnBasic.probabilities)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 5); // Limit to top 5 in side-by-side mode

        sortedKnnBasicProbs.forEach(([category, prob]) => {
            const vnName = categoryTranslations[category] || category;
            const percent = (prob * 100).toFixed(1);

            const barRow = document.createElement('div');
            barRow.className = 'bar-row';
            barRow.innerHTML = `
                <span class="bar-label" title="${vnName}">${vnName}</span>
                <div class="bar-outer">
                    <div class="bar-inner" style="width: 0%; background: var(--color-knn-basic); box-shadow: 0 0 8px var(--color-knn-basic-glow)"></div>
                </div>
                <span class="bar-value">${percent}%</span>
            `;
            compareKnnBasicBars.appendChild(barRow);

            setTimeout(() => {
                const inner = barRow.querySelector('.bar-inner');
                if (inner) inner.style.width = `${percent}%`;
            }, 50);
        });

        // --------------------------------------------------------
        // 2. POPULATE KNN ADVANCED COLUMN
        // --------------------------------------------------------
        compareKnnAdvancedSpeed.innerHTML = `<i class="fa-solid fa-gauge-high"></i> ${knnAdvanced.time_ms} ms`;
        compareKnnAdvancedClass.textContent = knnAdvanced.class;
        compareKnnAdvancedVn.textContent = knnAdvanced.vn_name || categoryTranslations[knnAdvanced.class] || knnAdvanced.class;
        compareKnnAdvancedConf.textContent = (knnAdvanced.confidence * 100).toFixed(1) + "%";
        compareKnnAdvancedAdvice.textContent = knnAdvanced.advice || "Không tìm thấy chỉ dẫn.";

        if (knnAdvanced.recyclable) {
            compareKnnAdvancedVn.style.color = 'var(--color-primary)';
        } else {
            compareKnnAdvancedVn.style.color = 'var(--color-danger)';
        }

        compareKnnAdvancedBars.innerHTML = '';
        const sortedKnnAdvancedProbs = Object.entries(knnAdvanced.probabilities)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 5);

        sortedKnnAdvancedProbs.forEach(([category, prob]) => {
            const vnName = categoryTranslations[category] || category;
            const percent = (prob * 100).toFixed(1);

            const barRow = document.createElement('div');
            barRow.className = 'bar-row';
            barRow.innerHTML = `
                <span class="bar-label" title="${vnName}">${vnName}</span>
                <div class="bar-outer">
                    <div class="bar-inner" style="width: 0%; background: var(--color-knn-advanced); box-shadow: 0 0 8px var(--color-knn-advanced-glow)"></div>
                </div>
                <span class="bar-value">${percent}%</span>
            `;
            compareKnnAdvancedBars.appendChild(barRow);

            setTimeout(() => {
                const inner = barRow.querySelector('.bar-inner');
                if (inner) inner.style.width = `${percent}%`;
            }, 50);
        });
    }
});
