"""Запуск из корня проекта и совместимость с прежними импортами."""

from src.flow_density import (
    input_nums_func,
    steps_calc_func,
    tensor_zeros_create,
    cuda_calc_transfer_func,
    k_var_filling,
    lambda_var_filling,
    calculations_func,
    filter_func,
    save_to_csv,
    graphics_create_func,
    main,
)


if __name__ == "__main__":
    main()
