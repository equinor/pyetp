import logging
import math
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pydantic

import energistics.base
from energistics.etp.v12.datatypes.any_sparse_array import AnySparseArray
from energistics.etp.v12.datatypes.array_of_boolean import ArrayOfBoolean
from energistics.etp.v12.datatypes.array_of_bytes import ArrayOfBytes
from energistics.etp.v12.datatypes.array_of_double import ArrayOfDouble
from energistics.etp.v12.datatypes.array_of_float import ArrayOfFloat
from energistics.etp.v12.datatypes.array_of_int import ArrayOfInt
from energistics.etp.v12.datatypes.array_of_long import ArrayOfLong
from energistics.etp.v12.datatypes.array_of_nullable_boolean import (
    ArrayOfNullableBoolean,
)
from energistics.etp.v12.datatypes.array_of_nullable_int import ArrayOfNullableInt
from energistics.etp.v12.datatypes.array_of_nullable_long import ArrayOfNullableLong
from energistics.etp.v12.datatypes.array_of_string import ArrayOfString
from energistics.types import ETPArrayType

ETPExtendedArrayType: typing.TypeAlias = ETPArrayType | AnySparseArray
ItemPrimitiveTypes: typing.TypeAlias = bool | int | float | str | bytes | None


ItemType: typing.TypeAlias = ETPExtendedArrayType | ItemPrimitiveTypes


def serialize_item(item: ItemType) -> typing.Any:
    if isinstance(item, ETPExtendedArrayType):
        return (
            type(item).avro_schema["fullName"],
            item.model_dump(by_alias=True),
        )

    return item


cls_list: list[type[ETPExtendedArrayType]] = [
    ArrayOfBoolean,
    ArrayOfNullableBoolean,
    ArrayOfInt,
    ArrayOfNullableInt,
    ArrayOfLong,
    ArrayOfNullableLong,
    ArrayOfFloat,
    ArrayOfDouble,
    ArrayOfString,
    ArrayOfBytes,
    AnySparseArray,
]


validator_map: dict[str, type[ETPExtendedArrayType]] = {
    c.full_name: c for c in cls_list
}


def validate_item(item: typing.Any) -> typing.Any:
    if isinstance(item, (tuple, list)):
        cls = validator_map.get(item[0])
        if cls is not None:
            return cls(**item[1])

    return item


ItemFromPythonType: typing.TypeAlias = (
    None  # null
    | bool  # boolean
    | int  # int and long
    | float  # float and double
    | str  # string
    | bytes  # bytes
    # ArrayOfBoolean and ArrayOfNullableBoolean
    | Sequence[bool | None]
    | npt.NDArray[np.bool_]
    | np.ma.MaskedArray[tuple[int], np.dtype[np.bool_]]
    # ArrayOfInt, ArrayOfLong, ArrayOfNullableInt and ArrayOfNullableLong
    | Sequence[int | None]
    | npt.NDArray[np.int32 | np.int64]
    | np.ma.MaskedArray[tuple[int], np.dtype[np.int32 | np.int64]]
    # ArrayOfFloat and ArrayOfDouble
    | Sequence[float]
    | npt.NDArray[np.float32 | np.float64]
    | Sequence[str]  # ArrayOfString
    | Sequence[bytes]  # ArrayOfBytes
    # ETP array types
    | ETPExtendedArrayType
)


logger = logging.getLogger(__name__)


@energistics.base.add_avro_metadata
class DataValue(energistics.base.ETPBaseModel):
    _avro_schema: typing.ClassVar[energistics.base.AvroSchemaType] = {
        "type": "record",
        "namespace": "Energistics.Etp.v12.Datatypes",
        "name": "DataValue",
        "fields": [
            {
                "name": "item",
                "type": [
                    "null",
                    "boolean",
                    "int",
                    "long",
                    "float",
                    "double",
                    "string",
                    "Energistics.Etp.v12.Datatypes.ArrayOfBoolean",
                    "Energistics.Etp.v12.Datatypes.ArrayOfNullableBoolean",
                    "Energistics.Etp.v12.Datatypes.ArrayOfInt",
                    "Energistics.Etp.v12.Datatypes.ArrayOfNullableInt",
                    "Energistics.Etp.v12.Datatypes.ArrayOfLong",
                    "Energistics.Etp.v12.Datatypes.ArrayOfNullableLong",
                    "Energistics.Etp.v12.Datatypes.ArrayOfFloat",
                    "Energistics.Etp.v12.Datatypes.ArrayOfDouble",
                    "Energistics.Etp.v12.Datatypes.ArrayOfString",
                    "Energistics.Etp.v12.Datatypes.ArrayOfBytes",
                    "bytes",
                    "Energistics.Etp.v12.Datatypes.AnySparseArray",
                ],
            }
        ],
        "fullName": "Energistics.Etp.v12.Datatypes.DataValue",
        "depends": [
            "Energistics.Etp.v12.Datatypes.ArrayOfBoolean",
            "Energistics.Etp.v12.Datatypes.ArrayOfNullableBoolean",
            "Energistics.Etp.v12.Datatypes.ArrayOfInt",
            "Energistics.Etp.v12.Datatypes.ArrayOfNullableInt",
            "Energistics.Etp.v12.Datatypes.ArrayOfLong",
            "Energistics.Etp.v12.Datatypes.ArrayOfNullableLong",
            "Energistics.Etp.v12.Datatypes.ArrayOfFloat",
            "Energistics.Etp.v12.Datatypes.ArrayOfDouble",
            "Energistics.Etp.v12.Datatypes.ArrayOfString",
            "Energistics.Etp.v12.Datatypes.ArrayOfBytes",
            "Energistics.Etp.v12.Datatypes.AnySparseArray",
        ],
    }

    item: typing.Annotated[
        ItemType,
        pydantic.BeforeValidator(validate_item),
        pydantic.PlainSerializer(serialize_item),
    ]

    @classmethod
    def from_python(cls, item: ItemFromPythonType) -> typing.Self:
        if isinstance(
            item, None | bool | int | float | str | bytes | ETPExtendedArrayType
        ):
            return cls(item=item)

        # We check if `item` is a `MaskedArray` first as a masked array is also
        # an instance of a `np.ndarray`.
        if isinstance(item, np.ma.MaskedArray):
            match item.dtype:
                case np.bool_:
                    return cls(item=ArrayOfNullableBoolean(values=item))
                case np.int32:
                    return cls(item=ArrayOfNullableInt(values=item))
                case np.int64:
                    return cls(item=ArrayOfNullableLong(values=item))

            raise NotImplementedError(
                f"Numpy dtype '{item.dtype}' in a masked array does not have a "
                "matching nullable ETP array type."
            )

        if isinstance(item, np.ndarray):
            match item.dtype:
                case np.bool_:
                    return cls(item=ArrayOfBoolean(values=item))
                case np.int32:
                    return cls(item=ArrayOfInt(values=item))
                case np.int64:
                    return cls(item=ArrayOfLong(values=item))
                case np.float32:
                    return cls(item=ArrayOfFloat(values=item))
                case np.float64:
                    return cls(item=ArrayOfDouble(values=item))

            # Catch the variable length types `np.bytes_` and `np.str_` using
            # `np.issubdtype`.
            if np.issubdtype(item.dtype, np.bytes_):
                return cls(item=ArrayOfBytes(values=item))

            if np.issubdtype(item.dtype, np.str_):
                return cls(item=ArrayOfString(values=item))

            if item.dtype == np.dtype(object):
                raise NotImplementedError(
                    f"Numpy dtype '{item.dtype}' is not supported as a direct ETP "
                    "array type. If it contains 'None', consider using a masked "
                    "array instead."
                )

            raise NotImplementedError(
                f"Numpy dtype '{item.dtype}' does not have a matching ETP array type."
            )

        # These next checks will potentially iterate through all elements of
        # the lists several times. If the lists are very long, this can get
        # time-consuming. The assumption is that any lists being passed in are
        # for a short number of values, e.g., a list of strings for the custom
        # data in dataspaces. For large arrays use NumPy instead, or manually
        # choose the right ETP array type.
        if len(item) >= 1_000_000:
            logger.warning(
                "Item passed to `DataValue` is a very large Python Sequence "
                "(>= 1_000_000 elements). This will make it slow to determine the "
                "right ETP array type (manual instance-check of each element). "
                "Consider converting the array to the relevant NumPy or masked NumPy "
                "array. Or to the correct ETP array type directly."
            )

        # Get a set of all the types used in the `item`-argument. This limits
        # the number of times we need to iterate through the sequence of
        # elements in 'item'.
        type_set = {type(x) for x in item}

        if all(x is bool for x in type_set):
            return cls(item=ArrayOfBoolean(values=item))

        if all(x is type(None) or x is bool for x in type_set):
            return cls(item=ArrayOfNullableBoolean(values=item))

        i32_info = np.iinfo(np.int32)
        I32_MIN = i32_info.min
        I32_MAX = i32_info.max

        if all(x is int for x in type_set) and all(
            I32_MIN <= x <= I32_MAX for x in typing.cast(Sequence[int], item)
        ):
            return cls(item=ArrayOfInt(values=item))

        if all(x is type(None) or x is int for x in type_set) and all(
            x is None or I32_MIN <= x <= I32_MAX
            for x in typing.cast(Sequence[int | None], item)
        ):
            return cls(item=ArrayOfNullableInt(values=item))

        if all(x is int for x in type_set):
            return cls(item=ArrayOfLong(values=item))

        if all(x is type(None) or x is int for x in type_set):
            return cls(item=ArrayOfNullableLong(values=item))

        if all(x is str for x in type_set):
            return cls(item=ArrayOfString(values=item))

        if all(x is bytes for x in type_set):
            return cls(item=ArrayOfBytes(values=item))

        f32_info = np.finfo(np.float32)
        F32_MIN = float(f32_info.min)
        F32_MAX = float(f32_info.max)

        # NOTE: We do not handle a Python Sequence of NumPy-types.
        if all(x is float for x in type_set):
            if all(
                not math.isfinite(x) or F32_MIN <= x <= F32_MAX
                for x in typing.cast(Sequence[float], item)
            ):
                return cls(item=ArrayOfFloat(values=item))
            return cls(item=ArrayOfDouble(values=item))

        raise NotImplementedError(
            f"No conversion from the provided item types '{type_set}' to an ETP type "
            "in 'DataValue'."
        )
