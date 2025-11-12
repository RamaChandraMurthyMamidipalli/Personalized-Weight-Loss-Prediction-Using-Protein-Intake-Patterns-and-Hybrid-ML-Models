# %% [code] {"id":"cell-1-imports"}
# Cell 1: Imports
import pandas as pd
import numpy as np
import json
import ast  # For robust parsing
import warnings
from tqdm import tqdm # Progress bars
import matplotlib.pyplot as plt
import seaborn as sns
import pywt # For wavelet transforms
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # disables GPU
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # hides TF warnings



# Adam optimizer is often imported directly via tf.keras.optimizers.Adam
from tensorflow.keras.callbacks import EarlyStopping
import cvxpy as cp # Import cvxpy
import random # For PAIO evaluation sampling

# Configure settings
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 50)
tqdm.pandas() # Integrate tqdm with pandas apply
sns.set_style("whitegrid")

print("✅ Cell 1: All libraries imported.")
print(f"TensorFlow Version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU detected: {gpus[0].name}")
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("   Memory growth enabled.")
    except RuntimeError as e:
        print(f"   Error setting memory growth: {e}")
else:
    print("⚠️ No GPU detected by TensorFlow. Training will be slow.")

# %% [code] {"id":"cell-2-load-data"}
# Cell 2: Load Data
LOAD_SUCCESS = False
file_path = '/workspace/mfp-diaries.tsv' # Adjust if your file is elsewhere

try:
    df_raw = pd.read_csv(
        file_path,
        sep='\t',
        header=None,
        names=['user_id', 'date', 'food_entries', 'daily_summary']
    )
    print(f"✅ Cell 2: Successfully loaded data from '{file_path}'")
    print(f"   Total rows (logs) found: {len(df_raw)}")
    LOAD_SUCCESS = True
except FileNotFoundError:
    print(f"❌ ERROR: File not found at '{file_path}'. Check path.")
except Exception as e:
    print(f"❌ An error occurred loading data: {e}")

# %% [code] {"id":"cell-3-define-summary-parser"}
# Cell 3: Define daily_summary Parsing Function
if LOAD_SUCCESS:
    def parse_daily_summary(summary_str):
        if pd.isna(summary_str) or not isinstance(summary_str, str): return {}
        try:
            data = ast.literal_eval(summary_str)
            if not isinstance(data, dict): return {}
            totals = {item['name']: item['value'] for item in data.get('total', [])}
            goals = {item['name']: item['value'] for item in data.get('goal', [])}
            return {
                'total_calories': totals.get('Calories'), 'goal_calories': goals.get('Calories'),
                'total_protein': totals.get('Protein'), 'goal_protein': goals.get('Protein'),
                'total_carbs': totals.get('Carbs'), 'goal_carbs': goals.get('Carbs'),
                'total_fat': totals.get('Fat'), 'goal_fat': goals.get('Fat'),
            }
        except Exception: return {}
    print("✅ Cell 3: Robust parsing function 'parse_daily_summary' defined.")
else:
    print("Skipping Cell 3: Data loading failed.")

# %% [code] {"id":"cell-4-apply-summary-parser"}
# Cell 4: Apply Parsing and Create df_processed
PROCESS_SUCCESS = False
if LOAD_SUCCESS and 'parse_daily_summary' in locals():
    print("Parsing 'daily_summary' column... (This may take ~1-2 minutes)")
    summary_df = df_raw['daily_summary'].progress_apply(lambda x: pd.Series(parse_daily_summary(x)))
    print("\n✅ Parsing complete.")

    df_processed = pd.concat([df_raw[['user_id', 'date']], summary_df], axis=1)
    df_processed['date'] = pd.to_datetime(df_processed['date'])

    nutrient_cols = ['total_calories', 'goal_calories', 'total_protein', 'goal_protein',
                     'total_carbs', 'goal_carbs', 'total_fat', 'goal_fat']
    existing_cols = [col for col in nutrient_cols if col in df_processed.columns]
    if existing_cols:
         df_processed[existing_cols] = df_processed[existing_cols].apply(pd.to_numeric, errors='coerce')
         print(f"✅ Converted columns to numeric: {existing_cols}")

    if 'total_calories' in df_processed.columns and 'total_protein' in df_processed.columns:
        initial_rows = len(df_processed)
        df_processed = df_processed.dropna(subset=['total_calories', 'total_protein'], how='any')
        dropped_rows = initial_rows - len(df_processed)
        print(f"✅ Dropped {dropped_rows} rows with missing core nutrients.")
        print("✅ Cell 4: Clean 'df_processed' DataFrame created.")
        PROCESS_SUCCESS = True
        print("\n--- Clean Data Info ---")
        df_processed.info()
        print("\n--- Clean Data Head ---")
        print(df_processed.head())
    else:
        print("❌ ERROR: Core nutrient columns missing after parsing.")
else:
    print("Skipping Cell 4: Previous steps failed.")

# %% [code] {"id":"cell-5-feature-engineering"}
# Cell 5: Feature Engineering & Target Creation
FEATURE_SUCCESS = False
if PROCESS_SUCCESS:
    print("Step 1/3: Calculating daily adherence...")
    def calculate_adherence(total, goal):
        if pd.isna(total) or pd.isna(goal) or goal <= 0: return 0
        ratio = total / goal
        return 1 if (ratio >= 0.9 and ratio <= 1.2) else 0
    df_processed['protein_adherent'] = df_processed.apply(lambda row: calculate_adherence(row.get('total_protein'), row.get('goal_protein')), axis=1)
    df_processed['calories_adherent'] = df_processed.apply(lambda row: calculate_adherence(row.get('total_calories'), row.get('goal_calories')), axis=1)
    print("✅ Adherence columns created.")

    print("\nStep 2/3: Aggregating daily logs into user-level features...")
    agg_dict = {'date': ('date', 'count')}
    feature_cols = ['total_protein', 'total_calories', 'total_fat', 'total_carbs',
                    'goal_protein', 'goal_calories', 'protein_adherent', 'calories_adherent']
    for col in feature_cols:
        if col in df_processed.columns:
            agg_dict[f'avg_{col}'] = (col, 'mean')
            agg_dict[f'std_{col}'] = (col, 'std')
    user_features = df_processed.groupby('user_id').agg(**agg_dict).rename(columns={'date': 'total_days_logged'})
    user_features = user_features.fillna(0)
    min_log_days = 14
    initial_users = len(user_features)
    user_features = user_features[user_features['total_days_logged'] >= min_log_days]
    filtered_users = len(user_features)
    print(f"✅ Aggregation complete. Filtered users: {filtered_users} (removed {initial_users - filtered_users} with < {min_log_days} logs).")

    print("\nStep 3/3: Creating binary 'SUCCESS_LABEL'...")
    if 'avg_protein_adherent' in user_features.columns:
        adherence_col_target = 'avg_protein_adherent'
        adherence_threshold = user_features[adherence_col_target].quantile(0.70)
        print(f"Defining 'Success' as {adherence_col_target} > {adherence_threshold:.2f} (Top 30%)")
        user_features['SUCCESS_LABEL'] = (user_features[adherence_col_target] > adherence_threshold).astype(int)
        print("✅ Cell 5: 'user_features' DataFrame with SUCCESS_LABEL created.")
        FEATURE_SUCCESS = True
        print("\nDistribution of 'Success' labels:")
        print(user_features['SUCCESS_LABEL'].value_counts(normalize=True))
        print("\n--- Final User-Level DataFrame (user_features) ---")
        print(user_features.head())
    else:
        print("❌ ERROR: Cannot create SUCCESS_LABEL, 'avg_protein_adherent' column missing.")
else:
    print("Skipping Cell 5: Previous steps failed.")

# %% [code] {"id":"cell-6-denoising"}
# Cell 6: Wavelet Denoising (TEWTF - WTF part)
DENOISE_SUCCESS = False
if FEATURE_SUCCESS:
    print("Preparing data for Wavelet Denoising...")
    features_to_denoise = [col for col in user_features.columns if col.startswith(('avg_', 'std_')) and
                           col not in ['avg_protein_adherent', 'avg_calories_adherent', 'SUCCESS_LABEL',
                                       'total_days_logged', 'cluster']]
    if 'avg_protein_adherent' in user_features.columns: features_to_denoise.append('avg_protein_adherent')
    if 'avg_calories_adherent' in user_features.columns: features_to_denoise.append('avg_calories_adherent')
    print(f"Features selected for denoising: {features_to_denoise}")

    if not features_to_denoise:
         print("❌ ERROR: No features available to denoise.")
    else:
        X = user_features[features_to_denoise]
        y = user_features['SUCCESS_LABEL'] # Target variable

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=features_to_denoise, index=X.index)
        print("✅ Features scaled.")

        def wavelet_denoise(data_series, wavelet='db4', level=1, threshold_multiplier=0.1):
            coeffs = pywt.wavedec(data_series, wavelet, level=level)
            sigma = np.median(np.abs(coeffs[-level])) / 0.6745
            if np.isnan(sigma) or sigma == 0: sigma = 1e-6
            threshold = sigma * np.sqrt(2 * np.log(len(data_series))) * threshold_multiplier
            coeffs[1:] = [pywt.threshold(c, value=threshold, mode='soft') for c in coeffs[1:]]
            reconstructed_signal = pywt.waverec(coeffs, wavelet)
            return reconstructed_signal[:len(data_series)]

        print("Applying wavelet denoising...")
        X_denoised_df = X_scaled_df.copy()
        for col in tqdm(features_to_denoise):
            X_denoised_df[col] = wavelet_denoise(X_scaled_df[col])
        print("✅ Cell 6: Wavelet denoising complete.")
        DENOISE_SUCCESS = True
        print(X_denoised_df.head())
else:
    print("Skipping Cell 6: Previous steps failed.")

# %% [code] {"id":"cell-7-clustering"}
# Cell 7: Hierarchical Clustering (HC)
CLUSTER_SUCCESS = False
if DENOISE_SUCCESS:
    print("Performing Hierarchical Clustering...")
    sample_size_dendrogram = min(100, len(X_denoised_df))
    if sample_size_dendrogram > 0:
        X_sample_dendrogram = X_denoised_df.sample(sample_size_dendrogram, random_state=42)
        try:
            linked = linkage(X_sample_dendrogram, method='ward')
            plt.figure(figsize=(15, 7))
            dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True, truncate_mode='lastp', p=10)
            plt.title('Hierarchical Clustering Dendrogram (Sampled, Ward Linkage)')
            plt.xlabel('Sample Index or Cluster Size')
            plt.ylabel('Distance (Ward)')
            plt.show()
        except Exception as e:
            print(f"Could not generate dendrogram: {e}")
    else:
        print("Skipping dendrogram due to insufficient samples.")

    n_clusters = 4 # Define number of clusters
    print(f"\nApplying Agglomerative Clustering with {n_clusters} clusters...")
    agg_cluster = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    cluster_labels = agg_cluster.fit_predict(X_denoised_df)
    user_features['cluster'] = cluster_labels # Add cluster labels back to user_features
    print("✅ Cell 7: Clustering complete.")
    CLUSTER_SUCCESS = True
    print("\n--- Cluster Distribution ---")
    print(user_features['cluster'].value_counts())
else:
    print("Skipping Cell 7: Previous steps failed.")

# %% [code] {"id":"cell-8-hcmlp"}
# Cell 8: MLP Classifier (Using HC Clusters) - HCMLP
MLP_SUCCESS = False
if DENOISE_SUCCESS and CLUSTER_SUCCESS:
    print("Setting up MLP Classifier including HC Cluster features...")
    try:
        X_mlp_denoised = X_denoised_df.values
        cluster_labels = user_features[['cluster']].loc[X_denoised_df.index].values # Ensure alignment
        encoder = OneHotEncoder(sparse_output=False)
        cluster_features_encoded = encoder.fit_transform(cluster_labels)
        print(f"Cluster labels one-hot encoded into {cluster_features_encoded.shape[1]} features.")
        X_mlp_combined = np.hstack((X_mlp_denoised, cluster_features_encoded))
        print(f"Combined features shape: {X_mlp_combined.shape}")
        y_mlp = y.loc[X_denoised_df.index].values # Align y as well

        X_train, X_test, y_train, y_test = train_test_split(X_mlp_combined, y_mlp, test_size=0.20, random_state=42, stratify=y_mlp)
        print(f"Data split: {X_train.shape[0]} training, {X_test.shape[0]} testing samples.")

        model = Sequential([
            Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            Dropout(0.3), Dense(32, activation='relu'), Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        print("\nHCMLP Model Summary:"); model.summary()

        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        print("\nTraining HCMLP model...")
        history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, callbacks=[early_stopping], verbose=1)
        print("✅ Cell 8: HCMLP Model training complete.")
        MLP_SUCCESS = True

        print("\nEvaluating HCMLP model...")
        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
        print(f"\nTest Loss: {loss:.4f}"); print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        y_pred_proba = model.predict(X_test); y_pred = (y_pred_proba > 0.5).astype(int)
        print("\nClassification Report:"); print(classification_report(y_test, y_pred, target_names=['Non-Adherent (0)', 'Adherent (1)']))
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues'); plt.show()

    except Exception as e:
        print(f"❌ Error during HCMLP setup/training: {e}")
else:
    print("Skipping Cell 8: Previous steps failed.")

# %% [code] {"id":"cell-9-gan-setup-combined"}
# Cell 9: GAN Setup (Including Outlier Filtering)
GAN_SETUP_SUCCESS = False
if DENOISE_SUCCESS: # Need denoised data and target 'y'
    print("Setting up GAN and Filtering Outliers...")
    GAN_INPUT_DATA = None
    try:
        X_successful = X_denoised_df[y == 1].values
        # Use aligned y if MLP step aligned it
        if 'y_mlp' in locals() and len(y_mlp) == len(X_denoised_df):
             y_aligned = y.loc[X_denoised_df.index]
             X_successful = X_denoised_df[y_aligned == 1].values
        else:
             # Fallback, might have index issues if y wasn't aligned
             X_successful = X_denoised_df[y == 1].values
             
        n_features = X_successful.shape[1]
        latent_dim = 100
        print(f"Initial successful profiles: {X_successful.shape[0]}, Features: {n_features}")

        print("Filtering outliers...")
        # Need features_to_denoise list from Cell 6
        if 'features_to_denoise' in locals():
            df_real_successful_temp = pd.DataFrame(X_successful, columns=features_to_denoise)
            quantiles = df_real_successful_temp.quantile([0.01, 0.99])
            mask = df_real_successful_temp.apply(lambda x: (x >= quantiles.loc[0.01, x.name]) & (x <= quantiles.loc[0.99, x.name]), axis=0).all(axis=1)
            GAN_INPUT_DATA = X_successful[mask]
            removed_count = len(X_successful) - len(GAN_INPUT_DATA)
            print(f"Filtered users (1st-99th percentile): {len(GAN_INPUT_DATA)} (Removed {removed_count})")
            if len(GAN_INPUT_DATA) == 0: print("❌ ERROR: Outlier filtering removed all data!")
            else: print("✅ Outlier filtering complete.")
        else:
             print("❌ ERROR: 'features_to_denoise' list not found for filtering.")
             GAN_INPUT_DATA = X_successful # Fallback to unfiltered

    except Exception as e:
        print(f"❌ Error during initial data prep or filtering: {e}")
        GAN_INPUT_DATA = None

    def build_generator(ld, nf):
        m = Sequential(name='Generator')
        m.add(Dense(128, input_dim=ld)); m.add(LeakyReLU(alpha=0.2)); m.add(BatchNormalization(momentum=0.8))
        m.add(Dense(256)); m.add(LeakyReLU(alpha=0.2)); m.add(BatchNormalization(momentum=0.8))
        m.add(Dense(nf, activation='tanh')); return m
    def build_discriminator(ni):
        m = Sequential(name='Discriminator')
        m.add(Dense(256, input_dim=ni)); m.add(LeakyReLU(alpha=0.2))
        m.add(Dense(128)); m.add(LeakyReLU(alpha=0.2))
        m.add(Dense(1, activation='sigmoid')); return m

    N_BATCH = 128
    if GAN_INPUT_DATA is not None and len(GAN_INPUT_DATA) >= N_BATCH:
        BUFFER_SIZE = GAN_INPUT_DATA.shape[0]
        real_dataset = tf.data.Dataset.from_tensor_slices(GAN_INPUT_DATA.astype(np.float32))
        real_dataset = real_dataset.shuffle(BUFFER_SIZE).batch(N_BATCH, drop_remainder=True).prefetch(tf.data.AUTOTUNE)
        print(f"✅ tf.data.Dataset created from FILTERED data ({len(GAN_INPUT_DATA)} samples) with batch size {N_BATCH}.")

        print("Initializing models and optimizers...")
        generator = build_generator(latent_dim, n_features)
        discriminator = build_discriminator(n_features)
        generator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0003, beta_1=0.5)
        discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001, beta_1=0.5)
        cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        def discriminator_loss(real_output, fake_output):
            rl = cross_entropy(tf.ones_like(real_output) * 0.9, real_output)
            fl = cross_entropy(tf.ones_like(fake_output) * 0.1, fake_output); return rl + fl
        def generator_loss(fake_output):
            return cross_entropy(tf.ones_like(fake_output), fake_output)
        print("Loss functions defined.")
        print("\nGenerator Summary:"); generator.summary()
        print("\nDiscriminator Summary:"); discriminator.summary()
        GAN_SETUP_SUCCESS = True
    elif GAN_INPUT_DATA is not None:
        print(f"❌ ERROR: Not enough data ({len(GAN_INPUT_DATA)}) after filtering for batch size {N_BATCH}.")
    else:
        print("❌ ERROR: Cannot create tf.data.Dataset - Filtered data missing or empty.")
else:
     print("Skipping Cell 9: Previous steps failed.")

# %% [code] {"id":"cell-10-gan-train-step"}
# Cell 10: GAN Training Step Definition
if GAN_SETUP_SUCCESS:
    @tf.function
    def train_step(real_images_batch, batch_size):
        noise = tf.random.normal([batch_size, latent_dim])
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            generated_images = generator(noise, training=True)
            real_output = discriminator(real_images_batch, training=True)
            fake_output = discriminator(generated_images, training=True)
            gen_loss = generator_loss(fake_output)
            disc_loss = discriminator_loss(real_output, fake_output)
        gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
        gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
        generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
        discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))
        return gen_loss, disc_loss
    print("✅ Cell 10: GAN training step function defined.")
else:
    print("Skipping Cell 10: GAN setup failed.")

# %% [code] {"id":"cell-11-gan-train-loop"}
# Cell 11: GAN Training Loop
GAN_TRAIN_SUCCESS = False
if GAN_SETUP_SUCCESS and 'train_step' in locals():
    import time
    def train_gan_tfdata(dataset, batch_size, n_epochs=20000, n_eval=1000): # Using 20k epochs
        d_loss_hist, g_loss_hist = [], []
        print(f"\nStarting GAN training for {n_epochs} epochs...")
        start_time = time.time()
        for epoch in range(n_epochs):
            epoch_start_time = time.time()
            g_loss_epoch_avg = tf.keras.metrics.Mean()
            d_loss_epoch_avg = tf.keras.metrics.Mean()
            for real_batch in dataset:
                 g_loss, d_loss = train_step(real_batch, batch_size) # Pass batch_size
                 g_loss_epoch_avg.update_state(g_loss); d_loss_epoch_avg.update_state(d_loss)
            g_loss_val = g_loss_epoch_avg.result(); d_loss_val = d_loss_epoch_avg.result()
            g_loss_hist.append(g_loss_val); d_loss_hist.append(d_loss_val)
            if (epoch + 1) % (n_eval // 10) == 0: # Print less frequently
                 print(f'> Epoch {epoch+1}/{n_epochs}, d_loss={d_loss_val:.4f}, g_loss={g_loss_val:.4f}, time={time.time()-epoch_start_time:.2f}s')
        total_time = time.time() - start_time
        print(f"✅ Cell 11: GAN Training Complete. Total time: {total_time:.2f}s")
        return d_loss_hist, g_loss_hist

    N_EPOCHS_TFDATA = 20000 # Set epochs
    d_loss_tf, g_loss_tf = train_gan_tfdata(real_dataset, N_BATCH, n_epochs=N_EPOCHS_TFDATA)
    GAN_TRAIN_SUCCESS = True

    print("\n--- Plotting GAN Losses ---")
    plt.figure(figsize=(10, 5)); plt.plot(d_loss_tf, label='Discriminator Loss'); plt.plot(g_loss_tf, label='Generator Loss')
    plt.title('GAN Training Losses'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.show()
else:
    print("Skipping Cell 11: GAN setup failed.")

# %% [code] {"id":"cell-12-gan-generate-eval"}
# Cell 12: Generate Synthetic Data & Evaluate GAN
from scipy.stats import wasserstein_distance
if GAN_TRAIN_SUCCESS:
    if 'generate_latent_points' not in locals(): # Define if missing (e.g., after kernel restart)
        def generate_latent_points(ld, ns):
            xi = np.random.randn(ld * ns); xi = xi.reshape(ns, ld); return xi
        print("Helper function 'generate_latent_points' defined.")

    n_generate = 500
    latent_points = generate_latent_points(latent_dim, n_generate)
    X_synthetic_scaled = generator.predict(latent_points, verbose=0)
    if 'scaler' in locals() and 'features_to_denoise' in locals():
        X_synthetic = scaler.inverse_transform(X_synthetic_scaled)
        df_synthetic = pd.DataFrame(X_synthetic, columns=features_to_denoise)
        print(f"\n✅ Generated {n_generate} synthetic user profiles.")
        print("\n--- Stats: Synthetic Data ---"); print(df_synthetic.describe())

        # Comparison Data (Should be the filtered data used for training)
        comparison_real_data = None; comparison_label = None
        if 'GAN_INPUT_DATA' in locals() and GAN_INPUT_DATA is not None:
             try:
                 comparison_real_data = pd.DataFrame(scaler.inverse_transform(GAN_INPUT_DATA), columns=features_to_denoise)
                 comparison_label = 'Real Successful (Filtered)'
                 print("\n--- Comparing Synthetic vs. FILTERED Real Data ---")
                 print("\n--- Stats: Real Successful (Filtered) ---"); print(comparison_real_data.describe())
             except Exception as e: print(f"Error preparing filtered real data for comparison: {e}")

        # Plots and Distance Calculation
        if comparison_real_data is not None:
            nutrients_to_plot = ['avg_total_protein', 'avg_total_calories', 'avg_total_fat', 'avg_total_carbs']
            fig = plt.figure(figsize=(10, 6 * len(nutrients_to_plot)))
            fig.suptitle('GAN Quality: Distribution Comparison', fontsize=16, y=1.02)
            for i, nutrient in enumerate(nutrients_to_plot):
                if nutrient in comparison_real_data.columns and nutrient in df_synthetic.columns:
                    ax = fig.add_subplot(len(nutrients_to_plot), 1, i + 1)
                    sns.histplot(comparison_real_data[nutrient], color='blue', label=comparison_label, kde=True, stat='density', common_norm=False, ax=ax)
                    sns.histplot(df_synthetic[nutrient], color='orange', label='Synthetic', kde=True, stat='density', common_norm=False, ax=ax)
                    ax.set_title(f'Comparison: {nutrient}'); ax.legend()
            plt.tight_layout(rect=[0, 0.03, 1, 0.98]); plt.show()

            print("\n--- Wasserstein Distance (Lower is Better) ---")
            distances = {}
            for feature in features_to_denoise:
                if feature in comparison_real_data.columns and feature in df_synthetic.columns:
                    real_data = comparison_real_data[feature].dropna(); synth_data = df_synthetic[feature].dropna()
                    if len(real_data) > 0 and len(synth_data) > 0:
                         try: distances[feature] = wasserstein_distance(real_data, synth_data)
                         except Exception as e: print(f" Error {feature}: {e}")
                    else: print(f" Skipping {feature}: insufficient data.")
            if distances:
                sorted_distances = sorted(distances.items(), key=lambda item: item[1])
                features_sorted = [item[0] for item in sorted_distances]; values_sorted = [item[1] for item in sorted_distances]
                plt.figure(figsize=(12, 6)); plt.barh(features_sorted, values_sorted)
                plt.xlabel("Wasserstein Distance"); plt.title("GAN Quality: Wasserstein Distance (Real Filtered vs. Synthetic)"); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
        else: print("\nCannot plot/compare GAN - Real comparison data missing.")
    else: print("❌ ERROR: Scaler or feature list missing. Cannot inverse transform/evaluate GAN.")
else:
    print("Skipping Cell 12: GAN training failed or skipped.")

# %% [code] {"id":"cell-13-define-food-parser"}
# Cell 13: Define food_entries Parsing Function
FOOD_PARSE_FUNC_DEFINED = False
if LOAD_SUCCESS: # Need df_raw
    def parse_food_entries(entry_str):
        if pd.isna(entry_str) or not isinstance(entry_str, str) or not entry_str.strip(): return []
        extracted_foods = []
        try:
            meal_sessions = ast.literal_eval(entry_str)
            if not isinstance(meal_sessions, list): return []
            for session in meal_sessions:
                if not isinstance(session, dict) or 'dishes' not in session or not isinstance(session['dishes'], list): continue
                for dish in session['dishes']:
                     if not isinstance(dish, dict) or 'name' not in dish or 'nutritions' not in dish or not isinstance(dish['nutritions'], list): continue
                     food_name = dish.get('name', 'Unknown Food'); nutrients = {}
                     for ni in dish['nutritions']:
                         if isinstance(ni, dict) and 'name' in ni and 'value' in ni:
                             nn = ni['name']
                             if nn in ['Calories', 'Protein', 'Fat', 'Carbs']:
                                 try: nutrients[nn.lower()] = float(ni['value'])
                                 except (ValueError, TypeError): nutrients[nn.lower()] = 0.0
                     if nutrients: extracted_foods.append({'food_name': food_name, **nutrients})
        except Exception: return []
        return extracted_foods
    print("✅ Cell 13: Parsing function 'parse_food_entries' defined.")
    FOOD_PARSE_FUNC_DEFINED = True
else:
    print("Skipping Cell 13: Data loading failed.")

# %% [code] {"id":"cell-14-apply-food-parser"}
# Cell 14: Apply food_entries Parsing
FOOD_PARSE_APPLIED = False
if FOOD_PARSE_FUNC_DEFINED and 'df_raw' in locals():
    print("Applying 'parse_food_entries' to the DataFrame... (This takes time)")
    # Use df_processed if available and index matches df_raw, otherwise use df_raw
    target_df = df_processed if 'df_processed' in locals() and df_processed.index.equals(df_raw.index) else df_raw
    
    target_df['parsed_foods'] = target_df['food_entries'].progress_apply(parse_food_entries)
    print("\n✅ Parsing complete. 'parsed_foods' column added.")
    FOOD_PARSE_APPLIED = True

    # Ensure df_processed has the column if target_df was df_raw
    if target_df is df_raw and 'df_processed' in locals():
         df_processed['parsed_foods'] = target_df['parsed_foods'] # Add column by index

    print("\n--- Example 'parsed_foods' ---")
    sample_parsed = target_df[target_df['parsed_foods'].apply(len) > 0]['parsed_foods'].iloc[0]
    print(sample_parsed[:3])
    total_foods_parsed = target_df['parsed_foods'].apply(len).sum()
    print(f"\nApprox total food items parsed: {total_foods_parsed}")
else:
    print("Skipping Cell 14: Previous steps failed.")

# %% [code] {"id":"cell-15-infer-prefs"}
# Cell 15: Infer User Preferences (Food Frequency)
PREFS_INFERRED = False
if FOOD_PARSE_APPLIED and 'df_processed' in locals() and 'parsed_foods' in df_processed.columns:
    print("Aggregating food logs for frequency...")
    try:
        if 'user_id' not in df_processed.columns or 'date' not in df_processed.columns: raise ValueError("Missing user_id/date")
        df_foods_long = df_processed[['user_id', 'date', 'parsed_foods']].explode('parsed_foods').dropna(subset=['parsed_foods'])
        df_foods_long = df_foods_long[df_foods_long['parsed_foods'].apply(lambda x: isinstance(x, dict))]
        df_foods_long['food_name'] = df_foods_long['parsed_foods'].apply(lambda x: x.get('food_name', 'Unknown'))
        
        # Add nutrient extraction here IF needed for nutrient map (or do it in PAIO prep)
        df_foods_long['calories'] = df_foods_long['parsed_foods'].apply(lambda x: x.get('calories', 0))
        df_foods_long['protein'] = df_foods_long['parsed_foods'].apply(lambda x: x.get('protein', 0))
        df_foods_long['fat'] = df_foods_long['parsed_foods'].apply(lambda x: x.get('fat', 0))
        df_foods_long['carbs'] = df_foods_long['parsed_foods'].apply(lambda x: x.get('carbs', 0))

        user_food_counts = df_foods_long.groupby(['user_id', 'food_name']).size().reset_index(name='log_count')
        user_food_counts = user_food_counts.sort_values(by=['user_id', 'log_count'], ascending=[True, False])
        print(f"\n✅ Aggregation complete. Found {len(user_food_counts)} unique user-food combinations.")
        PREFS_INFERRED = True

        print("\n--- Example User 1 Prefs ---")
        print(user_food_counts[user_food_counts['user_id'] == 1].head(5))
        print("\n--- Overall Popular Foods ---")
        overall_food_counts = user_food_counts.groupby('food_name')['log_count'].sum().reset_index().sort_values('log_count', ascending=False)
        print(overall_food_counts.head(5))

    except Exception as e: print(f"❌ Error during preference aggregation: {e}")
else:
    print("Skipping Cell 15: Previous steps failed.")

# %% [code] {"id":"cell-16-paio-prep"}
# Cell 16: Prepare Data for PAIO
PAIO_PREP_SUCCESS = False
if PREFS_INFERRED and 'df_foods_long' in locals():
    TARGET_USER_ID = 1 # Choose a user
    print(f"Preparing PAIO data for User {TARGET_USER_ID}...")
    try:
        user_prefs_all = user_food_counts[user_food_counts['user_id'] == TARGET_USER_ID]
        if user_prefs_all.empty: raise ValueError(f"No preference data for user {TARGET_USER_ID}")

        # Create nutrient map from df_foods_long (already has nutrients)
        food_nutrient_map = df_foods_long[['food_name', 'calories', 'protein', 'fat', 'carbs']].drop_duplicates(subset=['food_name']).set_index('food_name')
        print(f"Nutrient map created for {len(food_nutrient_map)} foods.")

        user_foods = user_prefs_all['food_name'].tolist()
        user_nutrient_map = food_nutrient_map.loc[food_nutrient_map.index.isin(user_foods)]
        user_prefs = user_prefs_all.set_index('food_name').loc[user_nutrient_map.index]

        print(f"Filtering generic 'Quick Added...' entries for User {TARGET_USER_ID}...")
        initial_food_count = len(user_nutrient_map)
        user_nutrient_map = user_nutrient_map[~user_nutrient_map.index.str.startswith('Quick Added Calories', na=False)]
        user_prefs = user_prefs.loc[user_nutrient_map.index]
        removed_count = initial_food_count - len(user_nutrient_map)
        print(f"Removed {removed_count} generic entries. Remaining foods: {len(user_nutrient_map)}")

        if len(user_nutrient_map) == 0: raise ValueError("Filtering removed all foods!")
        if len(user_nutrient_map) != len(user_prefs): print("⚠️ Warning: Mismatch after filtering.")

        if 'df_synthetic' in locals() and not df_synthetic.empty:
            synthetic_target = df_synthetic.mean() # Use mean synthetic profile
            target_calories = synthetic_target.get('avg_total_calories', 1500)
            target_protein = synthetic_target.get('avg_total_protein', 80)
            target_fat = synthetic_target.get('avg_total_fat', 50)
            target_carbs = synthetic_target.get('avg_total_carbs', 150)
            print("\nSelected Target Nutrient Profile (Mean Synthetic):")
            print(f" - Cal: {target_calories:.0f}, Prot: {target_protein:.0f}g, Fat: {target_fat:.0f}g, Carb: {target_carbs:.0f}g")
            print("✅ Cell 16: Data prepared for PAIO.")
            PAIO_PREP_SUCCESS = True
        else: print("❌ ERROR: Synthetic data missing, cannot set target.")

    except Exception as e: print(f"❌ Error during PAIO data prep: {e}")
else:
    print("Skipping Cell 16: Previous steps failed.")

# %% [code] {"id":"cell-17-paio-optimize"}
# Cell 17: Define and Solve PAIO Optimization Problem
PAIO_SOLVE_SUCCESS = False
if PAIO_PREP_SUCCESS:
    print("\nSetting up CVXPY optimization problem...")
    try:
        foods = user_nutrient_map.index.tolist(); num_foods = len(foods)
        calories = user_nutrient_map['calories'].values; protein = user_nutrient_map['protein'].values
        fat = user_nutrient_map['fat'].values; carbs = user_nutrient_map['carbs'].values
        preferences = user_prefs['log_count'].values
        x = cp.Variable(num_foods, nonneg=True)
        objective = cp.Maximize(preferences @ x)
        constraints = []; constraints.append(x <= 5) # Upper bound
        tolerance = 0.10
        constraints.append(cp.sum(cp.multiply(calories, x)) >= target_calories * (1 - tolerance))
        constraints.append(cp.sum(cp.multiply(calories, x)) <= target_calories * (1 + tolerance))
        constraints.append(cp.sum(cp.multiply(protein, x)) >= target_protein * (1 - tolerance))
        constraints.append(cp.sum(cp.multiply(protein, x)) <= target_protein * (1 + tolerance))
        constraints.append(cp.sum(cp.multiply(fat, x)) >= target_fat * (1 - tolerance))
        constraints.append(cp.sum(cp.multiply(fat, x)) <= target_fat * (1 + tolerance))
        constraints.append(cp.sum(cp.multiply(carbs, x)) >= target_carbs * (1 - tolerance))
        constraints.append(cp.sum(cp.multiply(carbs, x)) <= target_carbs * (1 + tolerance))
        problem = cp.Problem(objective, constraints)

        print("Solving optimization problem..."); problem.solve(verbose=False)

        if problem.status == cp.OPTIMAL or problem.status == cp.OPTIMAL_INACCURATE:
            print(f"✅ Cell 17: Optimization successful (Status: {problem.status})!")
            PAIO_SOLVE_SUCCESS = True
            optimal_score = problem.value; food_quantities = x.value
            print(f"   Optimal objective value (Preference Score): {optimal_score:.2f}")
            recommended_foods = []; total_calc_calories, total_calc_protein, total_calc_fat, total_calc_carbs = 0, 0, 0, 0
            print("\n--- Recommended Diet Plan (Quantities > 0.1) ---")
            if food_quantities is not None:
                for i in range(num_foods):
                    if food_quantities[i] > 0.1:
                        food_name = foods[i]; quantity = food_quantities[i]
                        recommended_foods.append({'food': food_name, 'quantity': quantity})
                        print(f" - {food_name}: {quantity:.2f} servings/units")
                        total_calc_calories += calories[i] * quantity; total_calc_protein += protein[i] * quantity
                        total_calc_fat += fat[i] * quantity; total_calc_carbs += carbs[i] * quantity
                if not recommended_foods: print("   No foods selected with quantity > 0.1.")
                else: print(f"\n   Calculated Totals -> Cal: {total_calc_calories:.0f}, Prot: {total_calc_protein:.0f}g, Fat: {total_calc_fat:.0f}g, Carb: {total_calc_carbs:.0f}g")
            else: print("   Solver returned optimal status but solution is None.")
        else: print(f"❌ Optimization Problem Status: {problem.status}")
    except Exception as e: print(f"❌ An unexpected error occurred during optimization: {e}")
else:
    print("Skipping Cell 17: PAIO data prep failed.")

# %% [code] {"id":"cell-18-paio-eval"}
# Cell 18: PAIO Plan Evaluation
if PAIO_SOLVE_SUCCESS:
    print("\n--- PAIO Plan Nutrient Deviation from Target ---")
    deviation_calories = ((total_calc_calories - target_calories) / target_calories) * 100
    deviation_protein = ((total_calc_protein - target_protein) / target_protein) * 100 if target_protein else 0
    deviation_fat = ((total_calc_fat - target_fat) / target_fat) * 100 if target_fat else 0
    deviation_carbs = ((total_calc_carbs - target_carbs) / target_carbs) * 100 if target_carbs else 0
    print(f" Calories Deviation: {deviation_calories:.2f}% (Target: {target_calories:.0f}, Actual: {total_calc_calories:.0f})")
    print(f" Protein Deviation:  {deviation_protein:.2f}% (Target: {target_protein:.0f}, Actual: {total_calc_protein:.0f})")
    print(f" Fat Deviation:      {deviation_fat:.2f}% (Target: {target_fat:.0f}, Actual: {total_calc_fat:.0f})")
    print(f" Carbs Deviation:    {deviation_carbs:.2f}% (Target: {target_carbs:.0f}, Actual: {total_calc_carbs:.0f})")
    print(f"\nMaximized Preference Score (using log_count): {optimal_score:.2f}")
    print("✅ Cell 18: PAIO evaluation complete.")
else:
    print("Skipping Cell 18: PAIO optimization failed or skipped.")