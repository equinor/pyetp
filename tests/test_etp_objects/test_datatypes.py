import datetime
import logging
import math
import random
import typing
import uuid

import numpy as np
import pydantic
import pytest

from energistics.etp.v12.datatypes import (
    AnyArray,
    AnySparseArray,
    AnySubarray,
    ArrayOfBoolean,
    ArrayOfBytes,
    ArrayOfDouble,
    ArrayOfFloat,
    ArrayOfInt,
    ArrayOfLong,
    ArrayOfNullableBoolean,
    ArrayOfNullableInt,
    ArrayOfNullableLong,
    ArrayOfString,
    Contact,
    DataValue,
    MessageHeader,
    ServerCapabilities,
    SupportedDataObject,
    SupportedProtocol,
    Uuid,
    Version,
)
from energistics.etp.v12.datatypes.data_value import (
    ItemFromPythonType,
    ItemType,
)
from energistics.etp.v12.datatypes.message_header import MessageHeaderFlags
from energistics.etp.v12.datatypes.object import DataObject, Dataspace, Resource
from energistics.etp.v12.protocol.core import CloseSession
from energistics.types import ETPArrayType, ETPBasicArrayType
from tests.test_etp_objects.conftest import avro_roundtrip, avro_roundtrip_uuid


@pytest.mark.parametrize(
    "array_instance",
    [
        ArrayOfBoolean(values=[True, True, False]),
        ArrayOfBytes(values=[b"\x00\x01\x04\xa4", b"\x76"]),
        ArrayOfDouble(values=[1.238532134e102, -1.2384932e-50]),
        ArrayOfFloat(values=[1.18e8, 13458.19, -0.000013]),
        ArrayOfInt(values=[1, -5, 102, 2**29 + 11]),
        ArrayOfLong(values=[2**54 - 1023, -(2**36) + 985, 1, -2]),
        ArrayOfNullableBoolean(values=[True, None, True, False, None]),
        ArrayOfNullableInt(values=[1, -5, -23, None, 2**13 - 27]),
        ArrayOfNullableLong(values=[2**34 - 23987, -12378596238, None]),
        ArrayOfString(values=["Hello", "goodbye"]),
    ],
)
def test_etp_array_types(
    array_instance: ETPArrayType,
) -> None:
    ret_array_instance = avro_roundtrip(array_instance)
    assert isinstance(ret_array_instance, ETPArrayType)
    np.testing.assert_equal(array_instance.values, ret_array_instance.values)


@pytest.mark.parametrize(
    "item",
    [
        None,
        True,
        random.randint(a=-(2**31), b=(2**31 - 1)),
        random.randint(a=-(2**63), b=(2**63 - 1)),
        (random.random() - 0.5) * 2e15,
        (random.random() - 0.5) * 2e53,
        "foobar string",
        ArrayOfBoolean(values=[True, True, False]),
        ArrayOfBytes(values=[b"\x00\x01\x04\xa4", b"\x76"]),
        ArrayOfDouble(values=[1.238532134e102, -1.2384932e-50]),
        ArrayOfFloat(values=[1.18e8, 13458.19, -0.000013]),
        ArrayOfInt(values=[1, -5, 102, 2**29 + 11]),
        ArrayOfLong(values=[2**54 - 1023, -(2**36) + 985, 1, -2]),
        ArrayOfNullableBoolean(values=[True, None, True, False, None]),
        ArrayOfNullableBoolean(
            values=np.ma.MaskedArray(
                [True, False, True, False, False],
                mask=[False, True, False, False, True],
                dtype=np.bool_,
            )
        ),
        ArrayOfNullableInt(values=[1, -5, -23, None, 2**13 - 27]),
        ArrayOfNullableInt(
            values=np.ma.MaskedArray(
                [1, -5, -23, 0, 2**13 - 27],
                mask=[False, False, False, True, False],
                dtype=np.int32,
            )
        ),
        ArrayOfNullableLong(values=[2**34 - 23987, -12378596238, None]),
        ArrayOfNullableLong(
            values=np.ma.MaskedArray(
                [2**34 - 23987, -12378596238, 0],
                mask=[False, False, True],
                dtype=np.int64,
            )
        ),
        ArrayOfString(values=["Hello", "goodbye"]),
        b"foobarbytes",
        AnySparseArray(
            slices=[
                AnySubarray(
                    start=10,
                    slice=AnyArray(item=ArrayOfDouble(values=np.random.random(10))),
                ),
                AnySubarray(
                    start=23,
                    slice=AnyArray(
                        item=ArrayOfBoolean(values=[True, False, True, False, False])
                    ),
                ),
                AnySubarray(
                    start=1,
                    slice=AnyArray(
                        item=ArrayOfInt(
                            values=np.random.randint(low=-10, high=10, size=20).astype(
                                np.int32
                            )
                        ),
                    ),
                ),
                AnySubarray(
                    start=-5,
                    slice=AnyArray(
                        item=ArrayOfLong(
                            values=2**51
                            * np.random.randint(
                                low=-10, high=10, size=20, dtype=np.int64
                            )
                        ),
                    ),
                ),
                AnySubarray(
                    start=523,
                    slice=AnyArray(
                        item=ArrayOfFloat(
                            values=np.random.random(10).astype(np.float32)
                        ),
                    ),
                ),
                AnySubarray(
                    start=0,
                    slice=AnyArray(
                        item=ArrayOfString(values=["foo", "bar", "baz", "hello"]),
                    ),
                ),
                AnySubarray(
                    start=0,
                    slice=AnyArray(
                        item=b"123adbnjkdsfhsd",
                    ),
                ),
            ],
        ),
    ],
)
def test_data_value(item: ItemType) -> None:
    dv = DataValue(item=item)
    ret_dv = avro_roundtrip(dv)

    assert isinstance(ret_dv, DataValue)
    assert type(ret_dv.item) is type(dv.item)

    if isinstance(
        dv.item,
        ETPArrayType,
    ):
        assert isinstance(ret_dv.item, ETPArrayType)
        assert isinstance(dv.item, ETPArrayType)
        if isinstance(ret_dv.item.values, np.ma.MaskedArray):
            ret_arr = typing.cast(np.ma.MaskedArray, ret_dv.item.values)
            arr = typing.cast(np.ma.MaskedArray, dv.item.values)
            np.testing.assert_equal(ret_arr.data, arr.data)
            np.testing.assert_equal(ret_arr.mask, arr.mask)
        else:
            np.testing.assert_equal(ret_dv.item.values, dv.item.values)
    elif isinstance(dv.item, AnySparseArray):
        assert isinstance(dv.item, AnySparseArray)
        assert isinstance(ret_dv.item, AnySparseArray)
        for ret_s, s in zip(ret_dv.item.slices, dv.item.slices):
            assert isinstance(s, AnySubarray) and isinstance(ret_s, AnySubarray)
            assert ret_s.start == s.start
            if isinstance(s.slice.item, bytes):
                assert s.slice.item == ret_s.slice.item
            else:
                assert isinstance(ret_s.slice.item, ETPBasicArrayType)
                assert isinstance(s.slice.item, ETPBasicArrayType)
                np.testing.assert_equal(ret_s.slice.item.values, s.slice.item.values)
    else:
        assert dv.item == ret_dv.item


@pytest.mark.parametrize(
    "type_item",
    [
        (type(None), None),
        (bool, True),
        (int, random.randint(a=-(2**31), b=(2**31 - 1))),
        (int, random.randint(a=-(2**63), b=(2**63 - 1))),
        (float, (random.random() - 0.5) * 2e15),
        (float, (random.random() - 0.5) * 2e53),
        (float, math.nan),
        (float, -math.inf),
        (str, "foobar string"),
        (ArrayOfBoolean, [True, True, False]),
        (ArrayOfBoolean, np.array([True, True, False], dtype=np.bool_)),
        (ArrayOfBytes, [b"\x00\x01\x04\xa4", b"\x76"]),
        (ArrayOfBytes, np.array([b"\x00\x01\x04\xa4", b"\x76"], dtype=np.bytes_)),
        (ArrayOfDouble, [1.238532134e102, -1.2384932e-50, -math.inf, math.nan]),
        (
            ArrayOfDouble,
            np.array(
                [1.238532134e102, -1.2384932e-50, -math.inf, math.nan], dtype=np.float64
            ),
        ),
        (ArrayOfFloat, [1.18e8, 13458.19, -0.000013, math.inf, math.nan]),
        (
            ArrayOfFloat,
            np.array(
                [1.18e8, 13458.19, -0.000013, math.inf, math.nan], dtype=np.float32
            ),
        ),
        (ArrayOfInt, [1, -5, 102, 2**29 + 11]),
        (ArrayOfInt, np.array([1, -5, 102, 2**29 + 11], dtype=np.int32)),
        (ArrayOfLong, [2**54 - 1023, -(2**36) + 985, 1, -2]),
        (ArrayOfLong, np.array([2**54 - 1023, -(2**36) + 985, 1, -2], dtype=np.int64)),
        (ArrayOfNullableBoolean, [True, None, True, False, None]),
        (
            ArrayOfNullableBoolean,
            np.ma.MaskedArray(
                [True, False, True, False, False],
                mask=[False, True, False, False, True],
                dtype=np.bool_,
            ),
        ),
        (ArrayOfNullableInt, [1, -5, -23, None, 2**13 - 27]),
        (
            ArrayOfNullableInt,
            np.ma.MaskedArray(
                [1, -5, -23, 0, 2**13 - 27],
                mask=[False, False, False, True, False],
                dtype=np.int32,
            ),
        ),
        (ArrayOfNullableLong, [2**34 - 23987, -12378596238, None]),
        (
            ArrayOfNullableLong,
            np.ma.MaskedArray(
                [2**34 - 23987, -12378596238, 0],
                mask=[False, False, True],
                dtype=np.int64,
            ),
        ),
        (ArrayOfString, ["Hello", "goodbye"]),
        (ArrayOfString, np.array(["Hello", "goodbye"], dtype=np.str_)),
        (bytes, b"foobarbytes"),
        (
            AnySparseArray,
            AnySparseArray(
                slices=[
                    AnySubarray(
                        start=10,
                        slice=AnyArray(item=ArrayOfDouble(values=np.random.random(10))),
                    ),
                    AnySubarray(
                        start=23,
                        slice=AnyArray(
                            item=ArrayOfBoolean(
                                values=[True, False, True, False, False]
                            )
                        ),
                    ),
                    AnySubarray(
                        start=1,
                        slice=AnyArray(
                            item=ArrayOfInt(
                                values=np.random.randint(
                                    low=-10, high=10, size=20
                                ).astype(np.int32)
                            ),
                        ),
                    ),
                    AnySubarray(
                        start=-5,
                        slice=AnyArray(
                            item=ArrayOfLong(
                                values=2**51
                                * np.random.randint(
                                    low=-10, high=10, size=20, dtype=np.int64
                                )
                            ),
                        ),
                    ),
                    AnySubarray(
                        start=523,
                        slice=AnyArray(
                            item=ArrayOfFloat(
                                values=np.random.random(10).astype(np.float32)
                            ),
                        ),
                    ),
                    AnySubarray(
                        start=0,
                        slice=AnyArray(
                            item=ArrayOfString(values=["foo", "bar", "baz", "hello"]),
                        ),
                    ),
                    AnySubarray(
                        start=0,
                        slice=AnyArray(
                            item=b"123adbnjkdsfhsd",
                        ),
                    ),
                ],
            ),
        ),
    ],
)
def test_data_value_from_python(type_item: tuple[type, ItemFromPythonType]) -> None:
    dv_type, item = type_item
    dv = DataValue.from_python(item)
    ret_dv = avro_roundtrip(dv)

    assert isinstance(ret_dv, DataValue)
    assert type(ret_dv.item) is type(dv.item)
    assert isinstance(dv.item, dv_type)

    if dv_type is not AnySparseArray:
        if dv_type in typing.get_args(ETPArrayType):
            direct_arr = dv_type(values=item)
            assert isinstance(dv.item, ETPArrayType)
            if isinstance(dv.item.values, np.ma.MaskedArray):
                arr = dv.item.values
                np.testing.assert_equal(direct_arr.values.data, arr.data)
                np.testing.assert_equal(direct_arr.values.mask, arr.mask)
            else:
                np.testing.assert_equal(direct_arr.values, dv.item.values)
        else:
            if type(item) is float and math.isnan(item):
                assert type(dv.item) is float and math.isnan(dv.item)
            else:
                assert dv.item == item


def test_supported_protocol() -> None:
    sp_core = SupportedProtocol(
        protocol=0,
        role="server",
        protocol_capabilities={
            "MaxDataArraySize": DataValue(item=10),
        },
    )
    assert sp_core.protocol_version == Version(major=1, minor=2)

    ret_sp_core = avro_roundtrip(sp_core)
    assert sp_core == ret_sp_core

    with pytest.raises(pydantic.ValidationError):
        SupportedProtocol(
            protocol=30,
            role="server",
        )
    with pytest.raises(pydantic.ValidationError):
        SupportedProtocol(
            protocol=0,
            role="producer",
        )
    with pytest.raises(pydantic.ValidationError):
        SupportedProtocol(
            protocol=0,
            role="server",
            protocol_capabilities={
                "MinDataArraySize": DataValue(item=10),
            },
        )


def test_dataspace(caplog: pytest.LogCaptureFixture) -> None:
    now = datetime.datetime.now(datetime.UTC)
    now_stamp = int(now.timestamp() * 1e6)

    path = "foo/bar"
    uri = f"eml:///dataspace('{path}')"

    ds = Dataspace(
        uri=uri,
        path=path,
        store_last_write=now_stamp,
        store_created=now_stamp,
    )

    ret_ds = avro_roundtrip(ds)
    assert ret_ds == ds
    assert isinstance(ret_ds, Dataspace)
    assert (
        datetime.datetime.fromtimestamp(ret_ds.store_last_write / 1e6, tz=datetime.UTC)
        == now
    )

    with caplog.at_level(logging.INFO):
        Dataspace(
            uri=uri,
            store_last_write=now_stamp,
            store_created=now_stamp,
        )
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "INFO"
        caplog.clear()

    with caplog.at_level(logging.INFO):
        Dataspace(
            uri=uri,
            path="foo/baz",
            store_last_write=now_stamp,
            store_created=now_stamp,
        )
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == "INFO"

    with pytest.raises(pydantic.ValidationError):
        Dataspace(
            uri="invalid-dataspace",
            store_last_write=now_stamp,
            store_created=now_stamp,
        )


def test_data_object() -> None:
    do = DataObject(
        resource=Resource(
            uri=f"eml:///dataspace('foo/bar')/witsml21.Well({uuid.uuid4()!s})",
            name="Welly",
            last_changed=10,
            store_last_write=2000,
            store_created=120,
            active_status="Active",
        ),
        data=b"not-a-valid-object",
    )

    assert do == avro_roundtrip(do)

    with pytest.raises(pydantic.ValidationError):
        DataObject(
            resource=Resource(
                uri=f"eml:///dataspace('foo/bar')/witsml21.Well({uuid.uuid4()!s})",
                name="Welly",
                last_changed=10,
                store_last_write=2000,
                store_created=120,
                active_status="Active",
            ),
        )

    with pytest.raises(pydantic.ValidationError):
        DataObject(
            resource=Resource(
                uri=f"eml:///dataspace('foo/bar')/witsml21.Well({uuid.uuid4()!s})",
                name="Welly",
                last_changed=10,
                store_last_write=2000,
                store_created=120,
                active_status="Active",
            ),
            blob_id=uuid.uuid4(),
            data=b"not-a-valid-object",
        )


def test_server_capabilites() -> None:
    sc = ServerCapabilities(
        application_name="test",
        application_version="1.2.3",
        contact_information=Contact(
            organization_name="org",
            contact_name="name",
            contact_phone="phone",
            contact_email="email",
        ),
        supported_compression=["gzip"],
        supported_encodings=["binary"],
        supported_formats=["xml"],
        supported_data_objects=[
            SupportedDataObject(
                qualified_type="eml20.*",
                data_object_capabilities={
                    "MaxDataObjectSize": DataValue(item=10),
                },
            ),
        ],
        supported_protocols=[
            SupportedProtocol(
                protocol=3,
                role="store",
            ),
            SupportedProtocol(
                protocol=9,
                role="store",
            ),
        ],
    )

    assert sc == avro_roundtrip(sc)


def test_messsage_header() -> None:
    mh = MessageHeader(
        protocol=1,
        message_type=2,
        correlation_id=0,
        message_id=2,
        message_flags=MessageHeaderFlags.FIN | MessageHeaderFlags.COMPRESSED,
    )

    assert mh == avro_roundtrip(mh)

    assert mh.is_final_message()
    assert mh.is_compressed()
    assert not mh.requests_acknowledgement()
    assert not mh.uses_extension_header()

    mh = MessageHeader.from_etp_protocol_body(
        CloseSession(reason="test"),
        message_flags=MessageHeaderFlags.FIN,
        message_id=46,
    )

    assert mh.protocol == CloseSession._protocol
    assert mh.message_type == CloseSession._message_type

    assert mh == avro_roundtrip(mh)

    assert mh.is_final_message()
    assert not mh.is_compressed()
    assert not mh.requests_acknowledgement()
    assert not mh.uses_extension_header()

    with pytest.raises(pydantic.ValidationError):
        MessageHeader.from_etp_protocol_body(
            CloseSession(),
            message_id=12,
            message_flags=MessageHeaderFlags.FIN | MessageHeaderFlags.COMPRESSED,
        )


def test_uuid() -> None:
    u = uuid.uuid4()
    etp_u_1 = Uuid(u)
    etp_u_2 = Uuid(u.bytes)
    etp_u_3 = Uuid(str(u))
    etp_u_4 = Uuid(etp_u_1)

    assert u == uuid.UUID(str(etp_u_1.root))
    assert etp_u_1 == etp_u_2 == etp_u_3 == etp_u_4

    assert etp_u_1 == avro_roundtrip_uuid(etp_u_1)
