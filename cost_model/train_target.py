import argparse
import numpy as np
import os
import xgboost as xgb
import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        type=str,
        help="Directory of profile data",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Directory of cost model output",
    )

    parser.add_argument(
        "--option",
        type=int,
        default=1,
        help="1: linear regression, 4: XGBoost",
    )

    args = parser.parse_args()

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    #####################################
    #   Read raw data
    #####################################
    N_b, N_c, N, Y = [], [], [], []
    with open(os.path.join(args.input_dir, "profile_data.txt"), "r") as f:
        for line in f:
            data = line.strip().split(" ")
            n_b, n_c, n, y = int(data[0]), int(data[1]), int(data[2]), float(data[3])
            N_b.append(n_b)
            N_c.append(n_c)
            N.append(n)
            Y.append(y)

    # N_b: batch size
    # N_c: context length
    # N: token length
    N_b, N_c, N, Y = np.array(N_b), np.array(N_c), np.array(N), np.array(Y)

    # Shuffle
    np.random.seed(1234)
    data_idx = np.arange(len(N_b))
    np.random.shuffle(data_idx)
    N_b, N_c, N, Y = N_b[data_idx], N_c[data_idx], N[data_idx], Y[data_idx]

    # Train-test split
    TRAIN_RATIO = 0.95
    NUM_TRAIN, NUM_TEST = int(len(N_b) * TRAIN_RATIO), len(N_b) - int(
        len(N_b) * TRAIN_RATIO
    )

    N_b_train, N_c_train, N_train, Y_train = (
        N_b[:NUM_TRAIN],
        N_c[:NUM_TRAIN],
        N[:NUM_TRAIN],
        Y[:NUM_TRAIN],
    )
    N_b_test, N_c_test, N_test, Y_test = (
        N_b[NUM_TRAIN:],
        N_c[NUM_TRAIN:],
        N[NUM_TRAIN:],
        Y[NUM_TRAIN:],
    )
    print(
        f"> Data split done with N={len(N_b)} \t N_train={len(N_b_train)} \t N_test={len(N_b_test)} \n"
    )

    # Linear regression start
    if args.option == 1:
        # 1) Train
        print(f"> Design = Linear regression \n")
        N_context = np.multiply(N_b_train, N_c_train)
        N_token = np.multiply(N_b_train, N_train)
        X_train = np.stack([N_context, N_token, np.ones_like(N_context)], axis=1)

        # Train
        s = time.time()
        theta, _, _, _ = np.linalg.lstsq(X_train, Y_train, rcond=None)
        e = time.time()

        theta_1, theta_2, theta_3 = theta
        print(f"> Train done in {(e-s)*1000: .2f} ms")
        print(
            f"\t theta_1: {theta_1: .4f} \t theta_2: {theta_2: .4f} \t theta_3: {theta_3: .4f}"
        )

        # 2) Test
        with open(os.path.join(args.output_dir, "compare_lin_regr.txt"), "w") as f:
            f.write("")
        N_context = np.multiply(N_b_test, N_c_test)
        N_token = np.multiply(N_b_test, N_test)

        Y_estim = theta_1 * N_context + theta_2 * N_token + theta_3
        mse = np.mean(np.power((Y_test - Y_estim), 2))
        print(f"Lin. regr. MSE: {mse: .4f}")
        for i in range(len(N_b_test)):
            with open(os.path.join(args.output_dir, "compare_lin_regr.txt"), "a") as f:
                f.write(f"{Y_test[i]} {Y_estim[i]}\n")

        # 3) Write results
        with open(os.path.join(args.output_dir, "lin_regr_param.txt"), "w") as f:
            f.write(f"{theta_1} {theta_2} {theta_3}\n")

    elif args.option == 4:
        N_total_tokens = N_b_train * N_train
        N_total_context = N_b_train * N_c_train

        X_train = np.stack([N_b_train, N_c_train, N_total_tokens], axis=1)
        print("> Design = XGBoost \n", flush=True)

        # 1) Train
        s = time.time()
        model = xgb.XGBRegressor(
            objective="reg:squarederror", n_estimators=100, max_depth=4
        )
        model.fit(X_train, Y_train)
        e = time.time()
        print(f"\t Train done in {(e-s)*1000: .2f} ms", flush=True)

        # 2) Test
        N_total_tokens = N_b_test * N_test
        N_total_context = N_b_test * N_c_test

        X_test = np.stack([N_b_test, N_c_test, N_total_tokens], axis=1)

        s = time.time()
        Y_estim = model.predict(X_test)
        e = time.time()
        print(f"> Inference in {(e-s)*1000: .2f} ms", flush=True)

        mse = np.mean(np.power((Y_test - Y_estim), 2))
        print(f"XGBoost MSE: {mse: .4f}")

        with open(os.path.join(args.output_dir, "compare_xgboost.txt"), "w") as f:
            f.write("")
        for i in range(len(N_b_test)):
            with open(os.path.join(args.output_dir, "compare_xgboost.txt"), "a") as f:
                f.write(f"{Y_test[i]} {Y_estim[i]}\n")

        model.save_model(os.path.join(args.output_dir, "xgboost.json"))
