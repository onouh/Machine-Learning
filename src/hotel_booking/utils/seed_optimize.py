# seed_optimize utility for ML experiments
# Usage: from src.hotel_booking.utils.seed_optimize import seed_optimize

def seed_optimize(model_factory, X, y, seed_range=range(42, 52), cv=5, 
                  scoring='neg_root_mean_squared_error', model_name='model', 
                  experiment_tag='seed_optimize'):
    seed_results = []
    for seed in seed_range:
        try:
            np.random.seed(seed)
            model = model_factory(seed)
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            cv_rmse = -scores.mean()
            cv_rmse_std = scores.std()
            seed_results.append({
                'seed': seed,
                'cv_rmse': round(cv_rmse, 2),
                'cv_rmse_std': round(cv_rmse_std, 2),
            })
        except Exception as e:
            seed_results.append({'seed': seed, 'error': str(e)[:80]})
    
    valid = [r for r in seed_results if 'error' not in r]
    if not valid:
        return {
            'model_name': model_name,
            'experiment_tag': experiment_tag,
            'seed_results': seed_results,
            'best_seed': None,
            'worst_seed': None,
            'avg_cv_rmse': None,
            'std_cv_rmse': None,
            'stability': 'FAILED',
            'error': 'All seeds produced errors',
        }
    
    best = min(valid, key=lambda x: x['cv_rmse'])
    worst = max(valid, key=lambda x: x['cv_rmse'])
    avg_rmse = np.mean([r['cv_rmse'] for r in valid])
    std_rmse = np.std([r['cv_rmse'] for r in valid])
    
    if std_rmse < 1.0:
        stability = 'GOOD'
    elif std_rmse < 3.0:
        stability = 'MODERATE'
    else:
        stability = 'POOR'
    
    return {
        'model_name': model_name,
        'experiment_tag': experiment_tag,
        'seed_results': valid,
        'best_seed': best['seed'],
        'worst_seed': worst['seed'],
        'avg_cv_rmse': round(avg_rmse, 2),
        'std_cv_rmse': round(std_rmse, 2),
        'stability': stability,
    }


# Example usage:
# from src.hotel_booking.utils.seed_optimize import seed_optimize
# import xgboost as xgb
# import lightgbm as lgb
# import numpy as np
# import pandas as pd
# from sklearn.model_selection import cross_val_score

# # XGBRegressor factory
# xgb_factory = lambda rs: xgb.XGBRegressor(
#     random_state=rs, n_estimators=100, verbosity=0
# )
# # Run optimization
# result = seed_optimize(
#     model_factory=xgb_factory, 
#     X=X_array, y=y_array,
#     seed_range=range(42, 52), cv=3,
#     scoring='neg_root_mean_squared_error',
#     model_name='XGBRegressor',
#     experiment_tag='regression_adr'
# )
# # Access results:
# print(f'Best seed: {result[\"best_seed"]}')
# print(f'Stability: {result[\"stability"]}')
# print(f'Avg CV RMSE: {result[\"avg_cv_rmse"]}')
