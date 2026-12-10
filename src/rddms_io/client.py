import asyncio
import concurrent.futures
import datetime
import inspect
import logging
import sys
import typing
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from types import TracebackType

import numpy as np
import numpy.typing as npt
from pydantic import SecretStr

import resqml_objects.v201 as ro
from energistics.array_mapping import (
    LogicalArrayTypeMapping,
    TransportArrayTypeMapping,
    get_logical_and_transport_array_types,
)
from energistics.base import ETPBaseProtocolModel
from energistics.etp.v12.datatypes import DataValue, Uuid
from energistics.etp.v12.datatypes.data_array_types import (
    DataArray,
    DataArrayIdentifier,
    DataArrayMetadata,
    GetDataSubarraysType,
    PutDataArraysType,
    PutDataSubarraysType,
    PutUninitializedDataArrayType,
)
from energistics.etp.v12.datatypes.data_value import ItemFromPythonType
from energistics.etp.v12.datatypes.object import (
    ContextInfo,
    ContextScopeKind,
    DataObject,
    Dataspace,
    RelationshipKind,
    Resource,
)
from energistics.etp.v12.protocol.data_array import (
    GetDataArrayMetadata,
    GetDataArrayMetadataResponse,
    GetDataArrays,
    GetDataArraysResponse,
    GetDataSubarrays,
    GetDataSubarraysResponse,
    PutDataArrays,
    PutDataArraysResponse,
    PutDataSubarrays,
    PutDataSubarraysResponse,
    PutUninitializedDataArrays,
    PutUninitializedDataArraysResponse,
)
from energistics.etp.v12.protocol.dataspace import (
    DeleteDataspaces,
    DeleteDataspacesResponse,
    GetDataspaces,
    GetDataspacesResponse,
    PutDataspaces,
    PutDataspacesResponse,
)
from energistics.etp.v12.protocol.discovery import (
    GetResources,
    GetResourcesEdgesResponse,
    GetResourcesResponse,
)
from energistics.etp.v12.protocol.store import (
    Chunk,
    DeleteDataObjects,
    DeleteDataObjectsResponse,
    GetDataObjects,
    GetDataObjectsResponse,
    PutDataObjects,
    PutDataObjectsResponse,
)
from energistics.etp.v12.protocol.transaction import (
    CommitTransaction,
    CommitTransactionResponse,
    RollbackTransaction,
    RollbackTransactionResponse,
    StartTransaction,
    StartTransactionResponse,
)
from energistics.types import ETPNumpyArrayType
from energistics.uris import DataObjectURI, DataspaceURI
from pyetp.client import (
    ETPClient,
    ETPError,
    ETPMessageTooLarge,
    etp_connect,
    timeout_intervals,
)
from pyetp.errors import (
    ETPTransactionFailure,
    parse_and_raise_response_errors,
)
from rddms_io.block_array import get_array_block_sizes
from rddms_io.data_types import LinkedObjects, RDDMSModel
from resqml_objects import parse_resqml_v201_object, serialize_resqml_v201_object
from resqml_objects.v201.utils import find_data_object_references, find_hdf5_datasets

logger = logging.getLogger(__name__)

if sys.version_info >= (3, 12):
    from itertools import batched
else:
    # Construct `batched` for Python 3.11 as it was introduced in Python 3.12.
    # We make it specialized for our use-case.
    def batched(iterable: bytes, n: int) -> typing.Iterator[tuple[int, ...]]:
        num_chunks = len(iterable) // n + int(len(iterable) % n != 0)
        for i in range(num_chunks):
            yield tuple(iterable[slice(i * n, (i + 1) * n)])


class RDDMSClient:
    """
    Client using ETP to communicate with an RDDMS (Reservoir Domain Data
    Management Services) server. It is specifically tailored towards the OSDU
    [open-etp-server](https://community.opengroup.org/osdu/platform/domain-data-mgmt-services/reservoir/open-etp-server)
    and made with the intention to make it easier to interact with RDDMS by
    exposing ergonomic user-facing functions.

    Notes
    -----
    The client is meant to be set up via
    [`rddms_connect`][rddms_io.client.rddms_connect].


    Parameters
    ----------
    etp_client
        An instance of [`ETPClient`][pyetp.client.ETPClient].
    """

    def __init__(self, etp_client: ETPClient) -> None:
        self.etp_client = etp_client
        self.task_limiter_upload_array = asyncio.Semaphore(10)
        self.task_limiter_download_array = asyncio.Semaphore(10)
        self.task_limiter_upload_model = asyncio.Semaphore(10)

    async def close(self) -> None:
        """
        Method used for manual closing of the ETP-connection when the client
        has been set up outside a context manager. For example, if the client
        has been made via an `await`-statement then this method should be used
        to stop the connection.

        Examples
        --------

            rddms_client = await rddms_connect(...)
            ...
            await rddms_client.close()
        """
        await self.etp_client.close()

    async def list_dataspaces(
        self, store_last_write_filter: datetime.datetime | int | None = None
    ) -> list[Dataspace]:
        """
        Method used to list all dataspaces on the ETP-server.

        Parameters
        ----------
        store_last_write_filter
            A parameter that can be used to limit the results to only include
            dataspaces that were written to after the time specified in the
            filter. The default is `None`, meaning all dataspaces will be
            included.

        Returns
        -------
        list[Dataspace]
            A list of ETP `Dataspace`-data objects. See section 23.43.10 of the
            ETP v1.2 standards documentation for an accurate description of the
            different fields.
        """

        if isinstance(store_last_write_filter, datetime.datetime):
            # Convert `datetime`-object to a microsecond resolution timestamp.
            store_last_write_filter = int(store_last_write_filter.timestamp() * 1e6)

        responses = await self.etp_client.send_and_recv(
            GetDataspaces(store_last_write_filter=store_last_write_filter)
        )
        parse_and_raise_response_errors(
            responses,
            GetDataspacesResponse,
            "RDDMSClient.list_dataspaces",
        )
        # Here we know that `responses` has type `list[GetDataspacesResponse]`
        dataspaces = [
            ds
            for response in responses
            # Explicitly cast `response` to `GetDataspacesResponse` (this has
            # been checked with the `parse_and_raise_response_errors`-function
            # above.
            for ds in typing.cast(GetDataspacesResponse, response).dataspaces
        ]

        return dataspaces

    async def delete_dataspace(self, dataspace_uri: DataspaceURI | str) -> None:
        """
        Method deleting a dataspace.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, for the dataspace to delete. If it
            is a dataspace path (on the form `'foo/bar'`) it will be converted
            to the dataspace uri `"eml:///dataspace('foo/bar')"`.
        """
        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))
        responses = await self.etp_client.send_and_recv(
            DeleteDataspaces(uris={dataspace_uri: dataspace_uri})
        )
        parse_and_raise_response_errors(
            responses,
            DeleteDataspacesResponse,
            "RDDMSClient.delete_dataspace",
        )
        assert any(
            # Cast `response` to `DeleteDataspacesResponse`. This has been
            # checked with `parse_and_raise_response_errors` above.
            dataspace_uri in typing.cast(DeleteDataspacesResponse, response).success
            for response in responses
        )

    async def create_dataspace(
        self,
        dataspace_uri: str | DataspaceURI,
        legal_tags: list[str] | None = None,
        other_relevant_data_countries: list[str] | None = None,
        owners: list[str] | None = None,
        viewers: list[str] | None = None,
        ignore_if_exists: bool = False,
        custom_data: Mapping[str, DataValue | ItemFromPythonType] | None = None,
    ) -> None:
        """
        Method creating a new dataspace on the ETP server. This function is
        limited to creating a single dataspace with optional access-control
        list (ACL) information.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, to create. If it is a dataspace
            path (on the form `'foo/bar'`) it will be converted to the
            dataspace uri `"eml:///dataspace('foo/bar')"`.
        legal_tags
            List of legal tag strings for the ACL. The default is `None`
            resulting in an empty list.
        other_relevant_data_countries
            List of data countries for the ACL. The default is `None` resulting
            in an empty list.
        owners
            List of owners ACL. The default is `None` resulting in an empty
            list.
        viewers
            List of viewers ACL. The default is `None` resulting in an empty
            list.
        ignore_if_exists
            When `True` the method silently ignores any `ETPError` with error
            code `5` (`EINVALID_ARGUMENT`). This error occurs if the dataspace
            already exists on the server. Otherwise, all errors are raised.
            Default is `False`.
        custom_data
            A key-value mapping for custom data that can be put on the ETP
            dataspace. If an ACL (`"legaltags"`,
            `"otherRelevantDataCountries"`, `"owners"` or `"viewers"`) occurs
            in both `custom_data` and as one of the keyword arguments, the
            keyword argument one is used. Default is `None`.
        """
        dataspace_uri = DataspaceURI.from_any_etp_uri(dataspace_uri)

        # A UTC timestamp in microseconds.
        now = int(datetime.datetime.now(tz=datetime.UTC).timestamp() * 1e6)

        custom_data = custom_data or {}
        custom_data = {
            **custom_data,
            # Ensure that we overwrite any repeated ACLs in the
            # `custom_data`-mapping.
            **({} if legal_tags is None else {"legaltags": legal_tags}),
            **(
                {}
                if other_relevant_data_countries is None
                else {"otherRelevantDataCountries": other_relevant_data_countries}
            ),
            **({} if owners is None else {"owners": owners}),
            **({} if viewers is None else {"viewers": viewers}),
        }

        # Convert metadata values to `etp.energistics.etp.v12.datatypes.DataValue`-objects.
        custom_data = {
            k: DataValue.from_python(item=v) if not isinstance(v, DataValue) else v
            for k, v in custom_data.items()
        }

        try:
            responses = await self.etp_client.send_and_recv(
                PutDataspaces(
                    dataspaces={
                        str(dataspace_uri): Dataspace(
                            uri=str(dataspace_uri),
                            path=dataspace_uri.dataspace,
                            store_created=now,
                            store_last_write=now,
                            custom_data=custom_data,
                        )
                    }
                )
            )
        except ETPError as e:
            if ignore_if_exists and e.code == 5:
                logger.info(
                    f"Ignoring error in RDDMSClient.create_dataspace with message '{e}'"
                )
                return

            raise

        parse_and_raise_response_errors(
            responses, PutDataspacesResponse, "RDDMSClient.create_dataspace"
        )
        assert any(
            str(dataspace_uri)
            # Cast `response` to `PutDataspacesResponse`. This has been
            # checked with `parse_and_raise_response_errors` above.
            in typing.cast(PutDataspacesResponse, response).success
            for response in responses
        )

    async def start_transaction(
        self,
        dataspace_uri: str | DataspaceURI,
        read_only: bool,
        debounce: bool | float = False,
    ) -> uuid.UUID:
        """
        Method issuing a `StartTransaction`-ETP message, with optional
        debouncing to retry in case the dataspace is occupied with a different
        write transaction. Note that this method (unlike the raw ETP-message)
        is limited to starting a transaction on a single dataspace.

        Parameters
        ----------
        dataspace_uri: str | DataspaceURI
            A dataspace URI, either as a string or a `DataspaceURI`-object.
        read_only: bool
            Set to `False` for writing, and `True` for reading. It is mandatory
            to use a transaction when writing, but optional for reading.
        debounce: bool | float
            Flag to toggle debouncing or maximum total debouncing time.
            If set to `True`, the client will continue to debounce forever
            until a transaction is started. Setting debounce to a floating
            point number will set a maximum total debouncing time (it will
            potentially retry several times within that window). Default is
            `False`, i.e., no debouncing is done, and failure to start a
            transaction will result in an error.

        Returns
        -------
        uuid.UUID
            A standard library UUID with the transaction uuid.
        """

        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))

        if isinstance(debounce, bool):
            total_timeout = None
        else:
            total_timeout = debounce

        for ti in timeout_intervals(total_timeout):
            try:
                responses = await self.etp_client.send_and_recv(
                    StartTransaction(
                        read_only=read_only, dataspace_uris=[dataspace_uri]
                    ),
                )
            except ETPError as e:
                # Check if the error corresponds to the ETP Error
                # `EMAX_TRANSACTIONS_EXCEEDED`.
                if e.code != 15:
                    raise

                if debounce:
                    logger.info(f"Failed to start transaction retrying in {ti} seconds")
                    await asyncio.sleep(ti)
                    continue

                raise

            parse_and_raise_response_errors(
                responses, StartTransactionResponse, "RDDMSClient.start_transaction"
            )

            assert len(responses) == 1
            response = responses[0]
            assert isinstance(response, StartTransactionResponse)

            if not response.successful:
                raise ETPTransactionFailure(str(response.failure_reason))

            transaction_uuid = uuid.UUID(str(response.transaction_uuid.root))
            logger.debug(f"Started transaction with uuid: {transaction_uuid}")
            return transaction_uuid

        raise ETPTransactionFailure(
            f"Failed to start transaction after {total_timeout} seconds",
        )

    async def commit_transaction(
        self,
        transaction_uuid: bytes | str | uuid.UUID | Uuid,
    ) -> None:
        """
        Method for commiting a transaction after completing all tasks that
        needs to be synchronized between the client and the server.

        Parameters
        ----------
        transaction_uuid: bytes | str | uuid.UUID | Uuid
            The transaction uuid for the current transaction. This will
            typically be the uuid from the
            `RDDMSClient.start_transaction`-method.
        """
        transaction_uuid = Uuid(transaction_uuid)
        responses = await self.etp_client.send_and_recv(
            CommitTransaction(transaction_uuid=transaction_uuid),
        )

        assert len(responses) == 1
        response = responses[0]
        assert isinstance(response, CommitTransactionResponse)

        if not response.successful:
            raise ETPTransactionFailure(str(response))

        logger.debug("Commited transaction with uuid: {transaction_uuid}")

    async def rollback_transaction(
        self, transaction_uuid: bytes | str | uuid.UUID | Uuid
    ) -> None:
        """
        Method for cancelling a running transaction. This will tell the server
        that it should disregard any changes incurred by the current
        transaction.

        Parameters
        ----------
        transaction_uuid: bytes | str | uuid.UUID | Uuid
            The transaction uuid for the current transaction. This will
            typically be the uuid from the
            `RDDMSClient.start_transaction`-method.
        """
        transaction_uuid = Uuid(transaction_uuid)
        responses = await self.etp_client.send_and_recv(
            RollbackTransaction(transaction_uuid=transaction_uuid)
        )

        parse_and_raise_response_errors(
            responses, RollbackTransactionResponse, "RDDMSClient.rollback_transaction"
        )

        assert len(responses) == 1
        response = responses[0]
        assert isinstance(response, RollbackTransactionResponse)

        if not response.successful:
            raise ETPTransactionFailure(str(response))

    async def list_objects_under_dataspace(
        self,
        dataspace_uri: DataspaceURI | str,
        data_object_types: Sequence[str | type[ro.AbstractCitedDataObject]] = [],
        count_objects: bool = True,
        store_last_write_filter: int | None = None,
    ) -> list[Resource]:
        """
        This method will list all objects under a given dataspace.

        Parameters
        ----------
        dataspace_uri
            The uri of the dataspace to list objects.
        data_object_types
            Object types to look for. This can either be a list of strings,
            e.g., `["eml20.*", "resqml20.obj_Grid2dRepresentation"]` to query
            all Energistic Common version 2.0-objects and
            `obj_Grid2dRepresentation`-objects from RESQML v2.0.1, or it can be
            a list of objects from `resqml_objects.v201`, e.g.,
            `[ro.obj_Grid2dRepresentation, ro.obj_LocalDepth3dCrs]`. Default is
            `[]`, i.e., an empty list which means that all data object types
            will be returned.
        count_objects
            Toggle if the number of target and source objects should be
            counted. Default is `True`.
        store_last_write_filter
            Filter to only include objects that are written after the provided
            datetime or timestamp. Default is `None`, meaning no filter is
            applied. Note that the timestamp should be in microsecond
            resolution.

        Returns
        -------
        list[Resource]
            A list of
            [`Resource`][energistics.etp.v12.datatypes.object.Resource]-objects.
        """
        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))
        data_object_types = [
            dot if isinstance(dot, str) else dot.get_qualified_type()
            for dot in data_object_types
        ]

        gr = GetResources(
            context=ContextInfo(
                uri=dataspace_uri,
                depth=1,  # Ignored when `scope="self"`.
                data_object_types=data_object_types,
                # TODO: Check if `navigable_edges` give any different results.
                navigable_edges="Primary",
            ),
            scope="self",
            count_objects=count_objects,
            store_last_write_filter=store_last_write_filter,
            # Use the `list_linked_objects`-method below to see edges.
            include_edges=False,
        )

        responses = await self.etp_client.send_and_recv(gr)

        parse_and_raise_response_errors(
            responses, GetResourcesResponse, "RDDMSClient.list_objects_under_dataspace"
        )
        return [
            resource
            for response in responses
            # We have checked that `responses` is of type
            # `list[GetResourcesResponse]` in the function
            # `parse_and_raise_response_errors` above.
            for resource in typing.cast(GetResourcesResponse, response).resources
        ]

    async def list_linked_objects(
        self,
        start_uri: DataObjectURI | str,
        data_object_types: Sequence[str | type[ro.AbstractCitedDataObject]] = [],
        store_last_write_filter: datetime.datetime | int | None = None,
        depth: int = 1,
    ) -> LinkedObjects:
        """
        Method listing all objects that are linked to the provided object uri.
        That is, starting from the object indexed by the uri `start_uri` it
        finds all objects (sources) that links to it, and all objects (targets)
        it links to.

        Parameters
        ----------
        start_uri
            An ETP data object uri to start the query from.
        data_object_types
            A filter to limit which types of objects to include in the results.
            As a string it is on the form `eml20.obj_EpcExternalPartReference`
            for a specific object, or `eml20.*` for all Energistics Common
            objects. For the RESQML v2.0.1 objects it is similarlarly
            `resqml20.*`, or a specific type instead of the wildcard `*`. This
            can also be classes from `resqml_objects.v201`, in which case the
            filter will be constructed. Default is `[]`, meaning no filter is
            applied.
        store_last_write_filter
            Filter to only include objects that are written after the provided
            datetime or timestamp. Default is `None`, meaning no filter is
            applied. Note that the timestamp should be in microsecond
            resolution.
        depth
            The number of links to return. Setting `depth = 1` will only return
            targets and sources that are directly linked to the start object.
            With `depth = 2` we get links to objects that links to the targets
            and sources of the start object. Default is `1`.

        Returns
        -------
        LinkedObjects
            A container (`NamedTuple`) with resources and edges for the sources
            and targets of the start-object.
        """
        start_uri = str(start_uri)
        data_object_types = [
            dot if isinstance(dot, str) else dot.get_qualified_type()
            for dot in data_object_types
        ]
        if isinstance(store_last_write_filter, datetime.datetime):
            # Convert `datetime`-object to a microsecond resolution timestamp.
            store_last_write_filter = int(store_last_write_filter.timestamp() * 1e6)

        gr_sources = GetResources(
            context=ContextInfo(
                uri=start_uri,
                depth=depth,
                data_object_types=data_object_types,
                navigable_edges=RelationshipKind.PRIMARY,
            ),
            # Setting the scope to `SOURCES_OR_SELF` returns the start-object
            # resource _and_ the edge(s) between the start-object and its
            # sources.
            scope=ContextScopeKind.SOURCES_OR_SELF,
            count_objects=True,
            store_last_write_filter=store_last_write_filter,
            include_edges=True,
        )

        gr_targets = GetResources(
            context=ContextInfo(
                uri=start_uri,
                depth=depth,
                data_object_types=data_object_types,
                navigable_edges=RelationshipKind.PRIMARY,
            ),
            scope=ContextScopeKind.TARGETS_OR_SELF,
            count_objects=True,
            store_last_write_filter=store_last_write_filter,
            include_edges=True,
        )

        async with asyncio.TaskGroup() as tg:
            task_sources = tg.create_task(self.etp_client.send_and_recv(gr_sources))
            task_targets = tg.create_task(self.etp_client.send_and_recv(gr_targets))

        sources_responses = task_sources.result()
        targets_responses = task_targets.result()

        source_edges = [
            e
            for grer in filter(
                lambda e: isinstance(e, GetResourcesEdgesResponse), sources_responses
            )
            # The filter above only selects instances of
            # `GetResourcesEdgesResponse`, so the cast is only included for
            # type checkers.
            for e in typing.cast(GetResourcesEdgesResponse, grer).edges
        ]
        source_resources = [
            r
            for grr in filter(
                lambda e: isinstance(e, GetResourcesResponse), sources_responses
            )
            for r in typing.cast(GetResourcesResponse, grr).resources
        ]

        target_edges = [
            e
            for grer in filter(
                lambda e: isinstance(e, GetResourcesEdgesResponse), targets_responses
            )
            for e in typing.cast(GetResourcesEdgesResponse, grer).edges
        ]
        target_resources = [
            r
            for grr in filter(
                lambda e: isinstance(e, GetResourcesResponse), targets_responses
            )
            for r in typing.cast(GetResourcesResponse, grr).resources
        ]

        self_resource = next(
            filter(lambda r: r.uri == start_uri, source_resources + target_resources),
            None,
        )

        if self_resource is None:
            gr_self = GetResources(
                context=ContextInfo(
                    uri=start_uri,
                    depth=1,  # depth is required by contextInfo but is ignored when scope is "self"
                    data_object_types=[],
                    navigable_edges=RelationshipKind.PRIMARY,
                ),
                scope=ContextScopeKind.SELF,
            )
            self_responses = await self.etp_client.send_and_recv(gr_self)
            (self_resource,) = [
                r
                for grr in self_responses
                if isinstance(grr, GetResourcesResponse)
                for r in grr.resources
                if r.uri == start_uri
            ]

        # Remove "self" from list of resources.
        source_resources = list(
            filter(
                lambda sr: sr.uri != start_uri,
                source_resources,
            )
        )
        target_resources = list(
            filter(
                lambda tr: tr.uri != start_uri,
                target_resources,
            )
        )

        return LinkedObjects(
            start_uri=start_uri,
            self_resource=self_resource,
            source_resources=source_resources,
            source_edges=source_edges,
            target_resources=target_resources,
            target_edges=target_edges,
        )

    async def list_array_metadata(
        self,
        ml_uris: Sequence[str | DataObjectURI],
    ) -> dict[str, dict[str, DataArrayMetadata]]:
        """
        Method used for listing array metadata for all connected arrays to the
        provided data object uris. This method downloads the data objects from
        the uris, and calls `RDDMSClient.list_object_array_metadata` to get the
        actual metadata. If the objects have already been downloaded, then
        using `RDDMSClient.list_object_array_metadata` will be more efficient.

        The purpose of this method is to provide a more convenient way of
        exploring an RDDMS server without needing to handle data objects. It is
        recommended to use `RDDMSClient.list_object_array_metadata` if the
        objects have already been downloaded.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris.

        Returns
        -------
        dict[str, dict[str, DataArrayMetadata]]
            A dictionary indexed by the data object uri, containing a new
            dictionary with the path in resource as the key and the metadata
            (the ETP datatype `DataArrayMetadata`) as the value. Note that if
            there is no array connected to a data object uri, there will be no
            entry in the returned dict for this uri.

        See Also
        --------
        [`RDDMSClient.list_object_array_metadata`][rddms_io.client.RDDMSClient.list_object_array_metadata]:
            A similar method that fetches the metadata from the objects
            themselves along with a dataspace uri. It is recommended to use
            `list_object_array_metadata` if you already have the objects in
            memory.
        """
        ml_objects = await self.download_models(
            ml_uris=ml_uris,
            download_arrays=False,
            download_linked_objects=False,
        )

        if not ml_objects:
            return {}

        ml_uris = [DataObjectURI.from_uri(uri) for uri in ml_uris]
        dataspace_uris = [DataspaceURI.from_any_etp_uri(uri) for uri in ml_uris]

        async with asyncio.TaskGroup() as tg:
            metadata_tasks = [
                tg.create_task(
                    self.list_object_array_metadata(
                        dataspace_uri=dataspace_uri,
                        ml_objects=[ml_object.obj],
                    )
                )
                for dataspace_uri, ml_object in zip(dataspace_uris, ml_objects)
            ]
        array_metadata = [t.result() for t in metadata_tasks]

        metadata_map: dict[str, dict[str, DataArrayMetadata]] = {}
        for am in array_metadata:
            metadata_map = {**metadata_map, **am}

        return metadata_map

    async def list_object_array_metadata(
        self,
        dataspace_uri: str | DataspaceURI,
        ml_objects: Sequence[ro.AbstractCitedDataObject],
    ) -> dict[str, dict[str, DataArrayMetadata]]:
        """
        Method used for listing array metadata for all connected arrays to the
        provided RESQML-objects. This method works by taking in a dataspace uri
        and the objects themselves (instead of their uris) as they would need
        to be downloaded to look up which arrays they link to.

        Parameters
        ----------
        dataspace_uri: str | DataspaceURI
            The ETP dataspace uri where the objects are located.
        ml_objects: Sequence[ro.AbstractCitedDataObject]
            A list (or any sequence) of objects that links to arrays.

        Returns
        -------
        dict[str, dict[str, DataArrayMetadata]]
            A dictionary indexed by the data object uri, containing a new
            dictionary with the path in resource as the key and the metadata
            (the ETP datatype `DataArrayMetadata`) as the value.

        See Also
        --------
        [`RDDMSClient.list_array_metadata`][rddms_io.client.RDDMSClient.list_array_metadata]:
            A similar method that looks up array metadata needing only the uris
            of the objects.
        """
        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))

        ml_uris = []
        tasks = []
        for obj in ml_objects:
            obj_dais = []
            for hdf5_dataset in find_hdf5_datasets(obj):
                path_in_resource = hdf5_dataset.path_in_hdf_file
                epc_uri = self.get_data_object_reference_uri(
                    dataspace_uri=dataspace_uri,
                    data_object_reference=hdf5_dataset.hdf_proxy,
                )

                dai = DataArrayIdentifier(
                    uri=epc_uri,
                    path_in_resource=path_in_resource,
                )
                obj_dais.append(dai)

            if obj_dais:
                ml_uris.append(
                    self.get_etp_data_object_uri(
                        dataspace_uri=dataspace_uri,
                        ml_object=type(obj),
                        object_uuid=obj.uuid,
                        object_version=obj.object_version,
                    )
                )
                task = self.etp_client.send_and_recv(
                    GetDataArrayMetadata(
                        data_arrays={dai.path_in_resource: dai for dai in obj_dais},
                    )
                )
                tasks.append(task)

        if not tasks:
            obj_uris = [
                self.get_etp_data_object_uri(
                    dataspace_uri=dataspace_uri,
                    ml_object=type(obj),
                    object_uuid=obj.uuid,
                    object_version=obj.object_version,
                )
                for obj in ml_objects
            ]
            logger.info(
                f"There were no arrays connected to input objects with uris: {obj_uris}"
            )
            return {}

        async with asyncio.TaskGroup() as tg:
            task_handles = [tg.create_task(task) for task in tasks]
        task_responses = [th.result() for th in task_handles]

        metadata_map = {}
        for uri, tr in zip(ml_uris, task_responses):
            parse_and_raise_response_errors(
                tr,
                GetDataArrayMetadataResponse,
                "RDDMSClient.list_array_metadata",
            )

            pirm: dict[str, DataArrayMetadata] = {}
            for response in tr:
                pirm = {
                    **pirm,
                    **typing.cast(
                        GetDataArrayMetadataResponse, response
                    ).array_metadata,
                }

            metadata_map[uri] = pirm

        return metadata_map

    async def upload_array(
        self,
        epc_uri: str | DataObjectURI,
        path_in_resource: str,
        data: npt.NDArray[ETPNumpyArrayType],
    ) -> None:
        """
        Method used for uploading a single array to an ETP server. This method
        will not work without the user setting up a transaction for writing to
        the relevant dataspace. It should not be necessary for a user to call
        this method, prefer `RDDMSClient.upload_model` instead.

        Parameters
        ----------
        epc_uri
            An ETP data object uri to an `obj_EpcExternalPartReference` that is
            connected to the object that links to the provided array.
        path_in_resource
            A key (typically a HDF5-key) that uniquely identifies the array
            along with the `epc_uri`. This key is found in the object that
            links to the provided array.
        data
            A NumPy-array with the data.

        See Also
        --------
        [`RDDMSClient.upload_model`][rddms_io.client.RDDMSClient.upload_model]:
            A higher-level method that wraps transaction handling, data object
            uploading and array uploading in one go.
        """
        # Fetch ETP logical and transport array types
        logical_array_type, transport_array_type = (
            get_logical_and_transport_array_types(data.dtype)
        )

        # Create identifier for the data.
        dai = DataArrayIdentifier(
            uri=str(epc_uri),
            path_in_resource=path_in_resource,
        )

        # Get current time as a UTC-timestamp.
        now = int(datetime.datetime.now(tz=datetime.UTC).timestamp() * 1e6)

        # Allocate space on server for the array.
        responses = await self.etp_client.send_and_recv(
            PutUninitializedDataArrays(
                data_arrays={
                    dai.path_in_resource: PutUninitializedDataArrayType(
                        uid=dai,
                        metadata=DataArrayMetadata(
                            dimensions=list(data.shape),
                            transport_array_type=transport_array_type,
                            logical_array_type=logical_array_type,
                            store_last_write=now,
                            store_created=now,
                        ),
                    ),
                },
            ),
        )

        assert len(responses) == 1
        response = responses[0]

        assert isinstance(response, PutUninitializedDataArraysResponse)
        assert len(response.success) == 1 and dai.path_in_resource in response.success

        # Check if we can upload the entire array in go, or if we need to
        # upload it in smaller blocks.
        if data.nbytes > self.etp_client.max_array_size:
            tasks = []

            # Get list with starting indices in each block, and a list with the
            # number of elements along each axis for each block.
            block_starts, block_counts = get_array_block_sizes(
                data.shape, data.dtype, self.etp_client.max_array_size
            )

            async with asyncio.TaskGroup() as tg:
                for starts, counts in zip(block_starts, block_counts):
                    # Create slice-objects for each block.
                    slices = tuple(
                        map(
                            lambda s, c: slice(s, s + c),
                            np.array(starts).astype(int),
                            np.array(counts).astype(int),
                        )
                    )

                    # Slice the array, and convert to the relevant ETP-array type.
                    # Note in particular the extra `.data`-after the call. The data
                    # should not be of type `DataArray`, but `AnyArray`, so we need
                    # to fetch it from the `DataArray`.
                    etp_subarray_data = DataArray.from_numpy_array(data[slices]).data
                    pdsa = PutDataSubarrays(
                        data_subarrays={
                            dai.path_in_resource: PutDataSubarraysType(
                                uid=dai,
                                data=etp_subarray_data,
                                starts=starts,
                                counts=counts,
                            ),
                        },
                    )

                    # Create an asynchronous task to upload a block to the
                    # ETP-server.
                    async with self.task_limiter_upload_array:
                        task = self.etp_client.send_and_recv(pdsa)
                        tasks.append(tg.create_task(task))

            # Collect all results from all blocks
            task_responses = [t.result() for t in tasks]

            # Flatten list of responses.
            responses = [
                response
                for task_response in task_responses
                for response in task_response
            ]

            # Check for successful responses.
            for response in responses:
                assert isinstance(response, PutDataSubarraysResponse)
                assert (
                    len(response.success) == 1
                    and dai.path_in_resource in response.success
                )

            # Return after uploading all sub arrays.
            return

        # Convert NumPy data-array to an ETP-transport array.
        etp_array_data = DataArray.from_numpy_array(data)

        # Pass entire array in one message.
        responses = await self.etp_client.send_and_recv(
            PutDataArrays(
                data_arrays={
                    dai.path_in_resource: PutDataArraysType(
                        uid=dai,
                        array=etp_array_data,
                    ),
                }
            )
        )

        assert len(responses) == 1
        response = responses[0]

        assert isinstance(response, PutDataArraysResponse)
        assert len(response.success) == 1 and dai.path_in_resource in response.success

    async def download_object_arrays(
        self,
        dataspace_uri: str | DataspaceURI,
        ml_object: ro.AbstractCitedDataObject,
    ) -> dict[str, npt.NDArray[ETPNumpyArrayType]]:
        """
        Method accepting a `dataspace_uri` (or dataspace path) and a
        RESQML-object, and downloading all attached arrays (if any). This
        method is mainly used as a helper method for
        [`RDDMSClient.download_models`][rddms_io.client.RDDMSClient.download_models].

        Parameters
        ----------
        dataspace_uri
            An ETP dataspace uri or path. This can be a string or a
            [`DataspaceURI`][energistics.uris.DataspaceURI]-object.
        ml_object
            An instance of a RESQML-object.

        Returns
        -------
        dict[str, npt.NDArray[ETPNumpyArrayType]]
            A dictionary mapping the `path_in_hdf_file`-keys in `ml_object` to
            the corresponding array. Empty if `ml_object` does not reference
            any arrays.

        See Also
        --------
        [`RDDMSClient.download_models`][rddms_io.client.RDDMSClient.download_models]:
            The "full" method downloading objects, arrays and potentially
            linked objects.
        """
        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))
        ml_hds = find_hdf5_datasets(ml_object)

        if len(ml_hds) == 0:
            logger.info(
                f"Object {type(ml_object).__name__}, titled "
                f"'{ml_object.citation.title}', does not reference any arrays."
            )

            return {}

        tasks = []
        for hdf5_dataset in ml_hds:
            path_in_resource = hdf5_dataset.path_in_hdf_file
            epc_uri = self.get_data_object_reference_uri(
                dataspace_uri=dataspace_uri,
                data_object_reference=hdf5_dataset.hdf_proxy,
            )
            task = self.download_array(
                epc_uri=epc_uri,
                path_in_resource=path_in_resource,
            )
            tasks.append(task)

        async with asyncio.TaskGroup() as tg:
            task_handles = [tg.create_task(task) for task in tasks]
        arrays = [th.result() for th in task_handles]
        data_arrays = {hdf.path_in_hdf_file: arr for hdf, arr in zip(ml_hds, arrays)}

        return data_arrays

    async def download_array(
        self,
        epc_uri: str | DataObjectURI,
        path_in_resource: str,
    ) -> npt.NDArray[ETPNumpyArrayType]:
        """
        Method used for downloading a single array from an ETP server. It
        should not be necessary for a user to call this method, prefer
        `RDDMSClient.download_models` instead.

        Parameters
        ----------
        epc_uri: str | DataObjectURI
            An ETP data object uri to an `obj_EpcExternalPartReference` that is
            connected to the object that links to the provided array.
        path_in_resource: str
            A key (typically a HDF5-key) that uniquely identifies the array
            along with the `epc_uri`. This key is found in the object that
            links to the provided array.

        Returns
        -------
        data: npt.NDArray[ETPNumpyArrayType]
            A NumPy-array with the data.

        See Also
        --------
        [`RDDMSClient.download_models`][rddms_io.client.RDDMSClient.download_models]:
            A higher-level method that wraps, data object and array downloading
            in one go.
        """
        # Create identifier for the data.
        dai = DataArrayIdentifier(
            uri=str(epc_uri),
            path_in_resource=path_in_resource,
        )

        responses = await self.etp_client.send_and_recv(
            GetDataArrayMetadata(data_arrays={dai.path_in_resource: dai}),
        )

        assert len(responses) == 1
        response = responses[0]

        assert isinstance(response, GetDataArrayMetadataResponse)
        assert (
            len(response.array_metadata) == 1
            and dai.path_in_resource in response.array_metadata
        )

        metadata = response.array_metadata[dai.path_in_resource]

        # Check if we can download the full array in a single message.
        if metadata.get_transport_array_size() >= self.etp_client.max_array_size:
            transport_dtype = TransportArrayTypeMapping.get_dtype(
                metadata.transport_array_type,
            )
            # NOTE: The logical array type is not yet supported by the
            # open-etp-server. As such the transport array type will be actual
            # array type used. We only add this call to prepare for when it
            # will be used.
            logical_dtype = LogicalArrayTypeMapping.get_dtype(
                metadata.logical_array_type,
            )
            if logical_dtype != np.dtype(np.bool_):
                # If this debug message is triggered we should test the
                # mapping.
                logger.debug(
                    "Logical array type has changed: "
                    f"{metadata.logical_array_type = }, with {logical_dtype = }"
                )

            # Get list with starting indices in each block, and a list with the
            # number of elements along each axis for each block.
            block_starts, block_counts = get_array_block_sizes(
                metadata.dimensions, transport_dtype, self.etp_client.max_array_size
            )

            tasks = []
            async with asyncio.TaskGroup() as tg:
                for i, (starts, counts) in enumerate(zip(block_starts, block_counts)):
                    task = self.etp_client.send_and_recv(
                        GetDataSubarrays(
                            data_subarrays={
                                self.data_subarrays_key(
                                    dai.path_in_resource, i
                                ): GetDataSubarraysType(
                                    uid=dai,
                                    starts=starts,
                                    counts=counts,
                                ),
                            },
                        ),
                    )
                    async with self.task_limiter_download_array:
                        tasks.append(tg.create_task(task))

            task_responses = [t.result() for t in tasks]
            responses = [
                response
                for task_response in task_responses
                for response in task_response
            ]

            # Assemble the full array from the subarrays in a separate thread
            # to avoid blocking the event loop.
            loop = asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                return await loop.run_in_executor(
                    executor,
                    self._assemble_subarray_from_blocks,
                    responses,
                    dai,
                    metadata.dimensions,
                    transport_dtype,
                    block_starts,
                    block_counts,
                )

        # Download the full array in one go.
        responses = await self.etp_client.send_and_recv(
            GetDataArrays(data_arrays={dai.path_in_resource: dai}),
        )

        assert len(responses) == 1
        response = responses[0]

        assert isinstance(response, GetDataArraysResponse)
        assert (
            len(response.data_arrays) == 1
            and dai.path_in_resource in response.data_arrays
        )

        return response.data_arrays[dai.path_in_resource].to_numpy_array()

    @staticmethod
    def data_subarrays_key(pir: str, i: int) -> str:
        return pir + f" ({i})"

    @staticmethod
    def _assemble_subarray_from_blocks(
        responses: list[ETPBaseProtocolModel],
        dai: DataArrayIdentifier,
        shape: Sequence[int],
        dtype: npt.DTypeLike,
        block_starts: list[list[int]],
        block_counts: list[list[int]],
    ) -> npt.NDArray[ETPNumpyArrayType]:
        for response in responses:
            assert isinstance(response, GetDataSubarraysResponse)

        data_blocks = []
        for i, response in enumerate(responses):
            assert isinstance(response, GetDataSubarraysResponse)
            assert (
                len(response.data_subarrays) == 1
                and RDDMSClient.data_subarrays_key(dai.path_in_resource, i)
                in response.data_subarrays
            )

            data_block = response.data_subarrays[
                RDDMSClient.data_subarrays_key(dai.path_in_resource, i)
            ].to_numpy_array()
            data_blocks.append(data_block)

        # Create a buffer for the data.
        data = np.zeros(shape, dtype=dtype)
        for data_block, starts, counts in zip(data_blocks, block_starts, block_counts):
            # Create slice-objects for each block.
            slices = tuple(
                map(
                    lambda s, c: slice(s, s + c),
                    np.array(starts).astype(int),
                    np.array(counts).astype(int),
                )
            )
            data[slices] = data_block

        return data

    async def upload_model(
        self,
        dataspace_uri: str | DataspaceURI,
        ml_objects: Sequence[ro.AbstractCitedDataObject],
        data_arrays: Mapping[str, npt.NDArray[ETPNumpyArrayType]] = {},
        handle_transaction: bool = True,
        debounce: bool | float = False,
    ) -> list[str]:
        """
        The main driver method for uploading data to an ETP server. This method
        takes in a dataspace uri (for uploading to multiple dataspaces you need
        to call `RDDMSClient.upload_model` multiple times), a set of
        RESQML-objects, and a mapping of data arrays that are indexed by their
        path in resource (which is found in the RESQML-objects as well).

        Parameters
        ----------
        dataspace_uri
            An ETP dataspace uri.
        ml_objects
            A sequence of RESQML v2.0.1-objects.
        data_arrays
            A mapping, e.g., a dictionary, of data arrays where the path in
            resources (found in the RESQML-objects) are the keys. Default is
            `{}`, meaning that only the RESQML-objects will be uploaded.
        handle_transaction
            A flag to toggle if `RDDMSClient.upload_model` should start and
            commit the transaction towards the dataspace. Default is `True`,
            and the method will ensure that the transaction handling is done
            correctly.
        debounce
            Parameter to decide if `RDDMSClient.upload_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.

        Returns
        -------
        list[str]
            A list of ETP data object uris to the uploaded objects.

        See Also
        --------
        [`RDDMSClient.download_models`][rddms_io.client.RDDMSClient.download_models]:
            The reverse operation.

        [`RDDMSClient.start_transaction`][rddms_io.client.RDDMSClient.start_transaction]:
            Method for setting up a transaction. It is only necessary to
            interact with this method if `handle_transaction=False`.

        [`RDDMSClient.commit_transaction`][rddms_io.client.RDDMSClient.commit_transaction]:
            Method for committing a transaction. It is only necessary to
            interact with this method if `handle_transaction=False`.
        """
        if not ml_objects:
            return []

        dataspace_uri = str(DataspaceURI.from_any_etp_uri(dataspace_uri))

        if handle_transaction:
            transaction_uuid = await self.start_transaction(
                dataspace_uri=dataspace_uri,
                read_only=False,
                debounce=debounce,
            )

        ml_uris = await self._upload_model(
            dataspace_uri,
            ml_objects=ml_objects,
            data_arrays=data_arrays,
        )

        if handle_transaction:
            await self.commit_transaction(transaction_uuid=transaction_uuid)

        return ml_uris

    async def _send_put_data_objects(
        self, pdo: PutDataObjects
    ) -> list[ETPBaseProtocolModel]:
        if len(pdo.data_objects) > 1:
            raise NotImplementedError(
                "We currently only support chunking a single data object at a time. "
                "Consider splitting up the data into separate "
                "`PutDataObjects`-messages first."
            )

        try:
            return await self.etp_client.send_and_recv(pdo)
        except ETPMessageTooLarge:
            logger.debug("The `PutDataObjects`-message is too big, starting chunking.")

        # We subtract space for header and body metadata in the chunk messages.
        # This should ideally be tested with the full size, then adjusted to a
        # lower number if we get an `ETPMessageTooLarge`-error.
        chunk_size = self.etp_client.max_size - 1000
        assert chunk_size > 0
        blob_id = str(uuid.uuid4())

        dob_key = next(iter(pdo.data_objects))
        dob = pdo.data_objects[dob_key]
        data = dob.data

        new_dob = DataObject(
            format=dob.format,
            blob_id=blob_id,
            resource=dob.resource,
        )
        new_pdo = PutDataObjects(data_objects={dob_key: new_dob})
        chunked_bytes = tuple(batched(data, n=chunk_size))

        chunks = [
            Chunk(
                blob_id=blob_id,
                data=b"".join([i.to_bytes() for i in chunk]),
                final=i == (len(chunked_bytes) - 1),
            )
            for i, chunk in enumerate(chunked_bytes)
        ]
        assert chunks[-1].final

        return await self.etp_client.send_and_recv(
            body=new_pdo,
            multi_part_bodies=chunks,
        )

    async def _upload_model(
        self,
        dataspace_uri: str,
        ml_objects: Sequence[ro.AbstractCitedDataObject],
        data_arrays: Mapping[str, npt.NDArray[ETPNumpyArrayType]],
    ) -> list[str]:
        logger.debug(
            f"Starting to upload model of {len(ml_objects)} objects and "
            f"{len(data_arrays)} arrays to dataspace '{dataspace_uri}'"
        )

        # A UTC timestamp in microseconds.
        now = int(datetime.datetime.now(tz=datetime.UTC).timestamp() * 1e6)

        ml_uris = []
        ml_hds = []
        tasks = []
        async with asyncio.TaskGroup() as tg:
            for obj in ml_objects:
                # Find all `Hdf5Dataset`-objects in the object.
                ml_hds.extend(find_hdf5_datasets(obj))

                uri = self.get_etp_data_object_uri(
                    dataspace_uri=dataspace_uri,
                    ml_object=type(obj),
                    object_uuid=obj.uuid,
                    object_version=obj.object_version,
                )
                ml_uris.append(uri)
                obj_xml = serialize_resqml_v201_object(obj)

                # Note that all objects passed in to this method is
                # expected to contain a `citation`-field.
                last_changed = obj.citation.last_update or obj.citation.creation
                if not isinstance(last_changed, datetime.datetime):
                    last_changed = last_changed.to_datetime()

                dob = DataObject(
                    format="xml",
                    data=obj_xml,
                    resource=Resource(
                        uri=uri,
                        name=obj.citation.title,
                        last_changed=int(last_changed.timestamp() * 1e6),
                        store_created=now,
                        store_last_write=now,
                        # This is only used by WITSML channel data objects.
                        active_status="Inactive",
                        # Not used in the Store-protocol.
                        source_count=None,
                        target_count=None,
                    ),
                )
                pdo = PutDataObjects(
                    data_objects={f"{dob.resource.name} -- {dob.resource.uri}": dob},
                )

                async with self.task_limiter_upload_model:
                    tasks.append(tg.create_task(self._send_put_data_objects(pdo)))

        task_responses = [t.result() for t in tasks]
        responses = [
            response for task_response in task_responses for response in task_response
        ]

        parse_and_raise_response_errors(
            responses, PutDataObjectsResponse, "RDDMSClient.upload_model"
        )

        logger.debug("Done uploading model objects. Starting on upload of arrays.")

        dataspace_path = DataspaceURI.from_uri(dataspace_uri).dataspace
        if dataspace_path is None:
            dataspace_path = ""

        uploaded_data_keys = []
        array_tasks = []
        for hdf5_dataset in ml_hds:
            path_in_resource = hdf5_dataset.path_in_hdf_file
            epc_uri = self.get_data_object_reference_uri(
                dataspace_uri=dataspace_path,
                data_object_reference=hdf5_dataset.hdf_proxy,
            )

            data = data_arrays[path_in_resource]
            uploaded_data_keys.append(path_in_resource)

            array_tasks.append(
                self.upload_array(
                    epc_uri=epc_uri,
                    path_in_resource=path_in_resource,
                    data=data,
                )
            )

        if len(data_arrays) > len(uploaded_data_keys):
            logger.warning(
                "Not all arrays were uploaded. The remaining array keys "
                f"{set(data_arrays) - set(uploaded_data_keys)} were not found in the "
                "provided objects."
            )

        async with asyncio.TaskGroup() as tg:
            for array_task in array_tasks:
                tg.create_task(array_task)

        logger.debug("Done uploading arrays.")
        return ml_uris

    async def download_models(
        self,
        ml_uris: Sequence[str | DataObjectURI],
        download_arrays: bool = False,
        download_linked_objects: bool = False,
        populate_linked_references: bool = False,
    ) -> list[RDDMSModel]:
        """
        Download RESQML-models from the RDDMS server.
        A model in this sense is a RESQML-object (with a given uri) and
        possibly with any connected arrays and referenced objects.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris.
        download_arrays
            A flag to toggle if any referenced arrays should be download
            alongside the RESQML-objects. Setting to `True` will populate
            [`RDDMSModel.arrays`][rddms_io.data_types.RDDMSModel.arrays]-field
            with a dictionary with the `path_in_hdf_file` as the key, and the
            arrays as the values. If the flag is set to `False` no arrays will
            be downloaded, and the corresponding field will be empty. Default
            is `False`.
        download_linked_objects
            Flag to toggle if linked objects (target-objects), i.e., objects
            referenced by objects from `ml_uris`. For example, setting the flag
            to `True` and passing in a single `obj_Grid2dRepresentation`-uri in
            the `ml_uris` will try to download any linked coordinate systems or
            any other referenced objects. The linked objects will be added to
            [`RDDMSModel.linked_models`][rddms_io.data_types.RDDMSModel.linked_models],
            along with arrays if `download_arrays=True`.
            Note that if any of the linked objects are already in `ml_uris`
            they will be included both as a top-level `RDDMSModel`, and as a
            linked-model under a model that references it. The method only
            looks for objects linked one level down (corresponding to `depth =
            1` in `GetResources`), and it will ignore
            `obj_EpcExternalPartReference`- and
            `EpcExternalPartReference`-objects.  Default is `False` meaning no
            linked objects will be downloaded.
        populate_linked_references
            When set to `True` (requires `download_linked_objects=True`),
            the ``DataObjectReference`` fields in each model's ``obj`` are
            replaced with the actual objects from ``linked_models`` via
            [`RDDMSModel.populate_data_references`][rddms_io.data_types.RDDMSModel.populate_data_references].
            Default is `False`.

        Returns
        -------
        list[RDDMSModel]
            A list of [`RDDMSModel`][rddms_io.data_types.RDDMSModel]-objects.
        """
        if len(ml_uris) == 0:
            raise ValueError("No uris in input 'ml_uris'")

        if populate_linked_references and not download_linked_objects:
            raise ValueError(
                "'populate_linked_references=True' requires "
                "'download_linked_objects=True'."
            )

        async with asyncio.TaskGroup() as tg:
            tasks = [
                tg.create_task(
                    self._download_model(
                        ml_uri=str(ml_uri),
                        download_arrays=download_arrays,
                        download_linked_objects=download_linked_objects,
                    )
                )
                for ml_uri in ml_uris
            ]
        models = [t.result() for t in tasks]

        if populate_linked_references:
            models = [
                model._replace(obj=model.populate_data_references()) for model in models
            ]

        return models

    async def _recv_get_data_objects(
        self, gdo: GetDataObjects
    ) -> list[ETPBaseProtocolModel]:
        if len(gdo.uris) > 1:
            raise NotImplementedError(
                "We only support chunking a single data object at at time. "
                "Split up the data into separate `GetDataObjects`-messages first."
            )

        responses = await self.etp_client.send_and_recv(gdo)

        if len(responses) == 1:
            return responses

        logger.debug("The `GetDataObjects`-message is too big, starting chunking.")
        gdor = responses.pop(0)
        assert isinstance(gdor, GetDataObjectsResponse)
        assert len(gdor.data_objects) == 1
        dob_key = next(iter(gdor.data_objects))
        dob = gdor.data_objects[dob_key]
        assert len(dob.data) == 0
        blob_id = dob.blob_id

        # TODO: This is a bug from the server sending an extra, empty
        # `GetDataObjectsResponse`-message after all the `Chunk`-messages.
        # For now we catch and pop it out of the list. This test should be
        # removed once the bug is fixed.
        if isinstance(responses[-1], GetDataObjectsResponse):
            bug_gdor = responses.pop(-1)
            assert isinstance(bug_gdor, GetDataObjectsResponse)
            assert bug_gdor.data_objects == {}

        # The returned `Chunk`-messages are sorted based on the message id in
        # the header (see `ETPClient.__receiver_loop`).
        assert all(isinstance(r, Chunk) for r in responses)
        assert all(typing.cast(Chunk, r).blob_id == blob_id for r in responses)
        assert typing.cast(Chunk, responses[-1]).final

        gdor.data_objects[dob_key].blob_id = None
        gdor.data_objects[dob_key].data = b"".join(
            [typing.cast(Chunk, r).data for r in responses]
        )

        return [gdor]

    async def _download_model(
        self,
        ml_uri: str,
        download_arrays: bool,
        download_linked_objects: bool,
    ) -> RDDMSModel:
        dataspace_uri = str(DataspaceURI.from_any_etp_uri(ml_uri))

        responses = await self._recv_get_data_objects(
            GetDataObjects(uris={ml_uri: ml_uri})
        )

        parse_and_raise_response_errors(
            responses, GetDataObjectsResponse, "RDDMSClient.download_model"
        )

        # This should be true when chunking is used as well. The ETP-client
        # should construct a (too large) `GetDataObjectsResponse`-message from
        # the different chunks.
        assert len(responses) == 1
        response = responses[0]
        assert isinstance(response, GetDataObjectsResponse)

        assert len(response.data_objects) == 1
        data_object = response.data_objects[ml_uri]

        ml_object = parse_resqml_v201_object(data_object.data)
        # We should only get top-level objects in return from the ETP-server.
        assert isinstance(ml_object, ro.AbstractCitedDataObject)

        linked_models = []
        if download_linked_objects:
            dors = find_data_object_references(ml_object)
            additional_uris = [
                self.get_data_object_reference_uri(
                    dataspace_uri=dataspace_uri,
                    data_object_reference=dor,
                )
                for dor in dors
            ]

            # Remove any `EpcExternalPartReference`-objects from the extra
            # uris.
            additional_uris = list(
                filter(lambda a: "EpcExternalPartReference" not in a, additional_uris)
            )

            if additional_uris:
                logger.info(f"Downloading linked objects with uris: {additional_uris}")
                async with asyncio.TaskGroup() as tg:
                    tasks = [
                        tg.create_task(
                            self._download_model(
                                ml_uri=au,
                                download_arrays=download_arrays,
                                # TODO: Allow downloading objects at a lower depth?
                                download_linked_objects=False,
                            )
                        )
                        for au in additional_uris
                    ]
                linked_models = [t.result() for t in tasks]

        if not download_arrays:
            return RDDMSModel(
                obj=ml_object,
                arrays={},
                linked_models=linked_models,
            )

        arrays = await self.download_object_arrays(
            dataspace_uri=dataspace_uri,
            ml_object=ml_object,
        )

        return RDDMSModel(
            obj=ml_object,
            arrays=arrays,
            linked_models=linked_models,
        )

    async def delete_model(
        self,
        ml_uris: Sequence[str | DataObjectURI],
        prune_contained_objects: bool = False,
        handle_transaction: bool = True,
        debounce: bool | float = False,
    ) -> None:
        """
        Method used for deleting a set of objects on an ETP server. In order
        for the deletion to be successful the objects to be deleted can not
        leave any dangling source-objects. That is, there can be no objects
        left on the ETP server that references the deleted objects.

        Parameters
        ----------
        ml_uris
            A list of ETP data object uris to delete.
        prune_contained_objects
            See section 9.3.4 in the ETP v1.2 standards documentation for an
            accurate description of this parameter. Default is `False` meaning
            no pruning is done.
        handle_transaction
            A flag to toggle if `RDDMSClient.delete_model` should start and
            commit the transaction towards the dataspace. Default is `True`,
            and the method will ensure that the transaction handling is done
            correctly.
        debounce
            Parameter to decide if `RDDMSClient.delete_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.
        """
        if not ml_uris:
            return

        uris = list(map(str, ml_uris))
        ddo = DeleteDataObjects(
            uris=dict(zip(uris, uris)),
            prune_contained_objects=prune_contained_objects,
        )

        if handle_transaction:
            dataspace_uris = [str(DataspaceURI.from_any_etp_uri(u)) for u in ml_uris]
            assert all(dataspace_uris[0] == du for du in dataspace_uris)
            transaction_uuid = await self.start_transaction(
                dataspace_uri=dataspace_uris[0], read_only=False, debounce=debounce
            )

        responses = await self.etp_client.send_and_recv(ddo)

        parse_and_raise_response_errors(
            responses,
            DeleteDataObjectsResponse,
            "RDDMSClient.delete_model",
        )

        if handle_transaction:
            await self.commit_transaction(transaction_uuid)

    async def delete_model_from_node(
        self,
        start_uri: str | DataObjectURI,
        prune_contained_objects: bool = True,
        handle_transaction: bool = True,
        debounce: bool | float = False,
        max_depth: int = 10,
        only_self_and_sources: bool = False,
    ) -> Sequence[str]:
        """
        Method used for deleting a model starting from a single uri
        `start_uri`. This method starts from `start_uri`, lists all targets and
        sources (up to a `max_depth`), and tries to delete them in one go. The
        purpose is to make it easier to start from "anywhere" in a model graph
        and remove everything connected to it.

        !!! Warning "Wide scope"

            Take care when using this method. It can potentially delete the
            head of a graph in order to remove a single branch. In this case
            other branches will still live on, but will now have lost the top
            node.

        !!! Warning "Stability"

            If the `max_depth`-parameter does not cover the full depth, or if
            any of the source objects have targets that are not directly linked
            to the start object, this method will fail. If so, a more manual
            and thorough search must be done to find all connected pieces.

        !!! Note "Hidden objects"

            There are (at least) two objects, the
            `obj_EpcExternalPartReference` and `obj_ActivityTemplate`, that
            will not be picked up when searching for linked objects. This means
            that they will not be deleted from the server (unless they are
            explicitly listed via their uris).

        Parameters
        ----------
        start_uri
            An ETP data object uri to the node object where the deletion will
            start.
        prune_contained_objects
            See section 9.3.4 in the ETP v1.2 standards documentation for an
            accurate description of this parameter. Default is `False` meaning
            no pruning is done.
        handle_transaction
            A flag to toggle if `RDDMSClient.delete_model` should start and
            commit the transaction towards the dataspace. Default is `True`,
            and the method will ensure that the transaction handling is done
            correctly.
        debounce
            Parameter to decide if `RDDMSClient.delete_model` should retry
            starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.
        max_depth
            This parameter is passed to the
            [`RDDMSClient.list_linked_objects`][rddms_io.client.RDDMSClient.list_linked_objects]
            as the `depth`-parameter. If there are targets beyond the maximum
            depth, the deletion will fail. Default is `10`, which should cover
            somewhat large models.

        only_self_and_sources
            Flag to toggle if targets (objects that are referenced from the
            `start_uri`-object) should be deleted. If a target object is the
            target of multiple objects, e.g., two independent
            `obj_Grid2dRepresentation`-objects point to the same
            `obj_LocalDepth3dCrs`, that target cannot be deleted as it would
            leave a source object with a reference to a non-existent object (it
            is enforced by the server). Setting `only_self_and_sources = True`
            this method will only attempt to delete the `start_uri`-object and
            its sources. The default is `False`, i.e., delete both sources and
            targets (and self).

        Returns
        -------
        Sequence[str]
            A list of ETP data object uris to the objects that were deleted.

        Raises
        ------
        ETPTransactionFailure
            Failed deletion will trigger an `ETPTransactionFailure`-exception.
            Typically this occurs if the deleted objects will leave dangling
            references behind.

        See Also
        --------
        [`RDDMSClient.list_linked_objects`][rddms_io.client.RDDMSClient.list_linked_objects]:
            A search method to find linked objects starting from a single uri.

        [`RDDMSClient.delete_model`][rddms_io.client.RDDMSClient.delete_model]:
            A delete method only attempting to delete the specified uris.
        """
        # We start by locking the dataspace for writing to prevent new data
        # coming in while searching for linked objects.
        if handle_transaction:
            dataspace_uri = DataspaceURI.from_any_etp_uri(start_uri)
            transaction_uuid = await self.start_transaction(
                dataspace_uri=dataspace_uri,
                read_only=False,
                debounce=debounce,
            )

        linked_objects = await self.list_linked_objects(
            start_uri=start_uri,
            depth=max_depth,
        )

        assert linked_objects.start_uri == start_uri

        if only_self_and_sources:
            ml_uris = list(
                {
                    linked_objects.start_uri,
                    *[sr.uri for sr in linked_objects.source_resources],
                }
            )
        else:
            ml_uris = list(
                # Construct set to remove any duplicate uris.
                {
                    linked_objects.start_uri,
                    *[sr.uri for sr in linked_objects.source_resources],
                    *[tr.uri for tr in linked_objects.target_resources],
                }
            )

        await self.delete_model(
            ml_uris=ml_uris,
            prune_contained_objects=prune_contained_objects,
            # Either the caller handles the transaction and debouncing, or we
            # do in the current method.
            handle_transaction=False,
            debounce=False,
        )

        if handle_transaction:
            await self.commit_transaction(transaction_uuid)

        logger.info(f"The objects with the following uris have been deleted: {ml_uris}")

        return ml_uris

    async def delete_dataspace_content(
        self,
        dataspace_uri: DataspaceURI | str,
        debounce: bool | float = False,
    ) -> None:
        """
        Method deleting all objects under a dataspace. This is meant to empty
        out a dataspace before optionally calling
        `RDDMSClient.delete_dataspace`. The method is equivalent to listing all
        objects under a dataspace by calling
        `RDDMSClient.list_objects_under_dataspace` and then passing in all uris
        to `RDDMSClient.delete_model`.

        Parameters
        ----------
        dataspace_uri
            The ETP dataspace uri, or path, for the dataspace to empty. If it
            is a dataspace path (on the form `'foo/bar'`) it will be converted
            to the dataspace uri `"eml:///dataspace('foo/bar')"`.
        debounce
            Parameter to decide if `RDDMSClient.delete_dataspace_content`
            should retry starting a transaction if it initially fails. See
            `RDDMSClient.start_transaction` for a more in-depth explanation of
            the parameter. Default is `False`, i.e., no debouncing will occur
            and the method will fail if it is unable to start a transaction.
        """

        resources = await self.list_objects_under_dataspace(
            dataspace_uri=dataspace_uri,
            count_objects=False,
        )
        uris = [r.uri for r in resources]

        logger.debug(f"Deleting {len(uris)} objects from dataspace: '{dataspace_uri}'")

        return await self.delete_model(
            ml_uris=uris,
            debounce=debounce,
        )

    @staticmethod
    def get_etp_data_object_uri(
        dataspace_uri: DataspaceURI | str | None,
        ml_object: ro.AbstractCitedDataObject | type[ro.AbstractCitedDataObject],
        object_uuid: str | uuid.UUID,
        object_version: str | None = None,
    ) -> str:
        """
        Method to set up an ETP data object uri given a dataspace, a
        RESQML-object type, and an object uuid (and an optional object
        version).

        Parameters
        ----------
        dataspace_uri
            A valid ETP dataspace uri, a string that can be made into a
            valid ETP dataspace uri, or `None` for the default namespace.
        ml_object
            Either an instance or a class of a RESQML-object.
        object_uuid
            A valid uuid as either a string or a `uuid.UUID`-object from the
            Python standard library.
        object_version
            An optional string with the object version of the RESQML-object. If
            `ml_object` is an instance it can be picked up from
            `ml_object.object_version`. Default is `None`.

        Returns
        -------
        str
            A valid ETP v1.2 data object uri as a string.

        See Also
        --------
        [`DataObjectURI`][energistics.uris.DataObjectURI]:
            Dataclass with validation and set up methods for ETP v1.2 data
            object uris.

        [`DataspaceURI`][energistics.uris.DataspaceURI]:
            Dataclass with validation and set up methods for ETP v1.2 dataspace
            uris.
        """
        dataspace = DataspaceURI.from_any_etp_uri(dataspace_uri).dataspace
        object_uuid = str(uuid.UUID(str(object_uuid)))
        domain = ml_object.get_domain()
        domain_version = ml_object.get_domain_version()

        object_type = (
            ml_object.__name__
            if inspect.isclass(ml_object)
            else type(ml_object).__name__
        )

        return str(
            DataObjectURI.from_parts(
                dataspace=dataspace,
                domain=domain,
                domain_version=domain_version,
                object_type=object_type,
                uuid=object_uuid,
                version=object_version,
            )
        )

    @staticmethod
    def get_data_object_reference_uri(
        dataspace_uri: DataspaceURI | str | None,
        data_object_reference: ro.DataObjectReference,
    ) -> str:
        """
        Method for setting up an ETP data object uri from a RESQML
        `DataObjectReference`-object. The purpose is to make it easer to find
        referenced objects on a remote server.

        Parameters
        ----------
        dataspace_uri
            A valid ETP dataspace uri, a string that can be made into a
            valid ETP dataspace uri, or `None` for the default namespace.
        data_object_reference
            An instance of a RESQML v2.0.1 `DataObjectReference`.

        Returns
        -------
        str
            A valid ETP v1.2 data object uri as a string.

        See Also
        --------
        [`RDDMSClient.get_etp_data_object_uri`][rddms_io.client.RDDMSClient.get_etp_data_object_uri]:
            The more general method for setting up a data object uri from an
            object type.
        """
        ml_object = data_object_reference.get_referenced_object_type()

        return RDDMSClient.get_etp_data_object_uri(
            dataspace_uri=dataspace_uri,
            ml_object=ml_object,
            object_uuid=data_object_reference.uuid,
            object_version=data_object_reference.version_string,
        )


class rddms_connect:
    """
    Connect to an RDDMS server via ETP.

    This class can act as:

    1. A context manager handling setup and tear-down of the connection.
    2. An asynchronous iterator which can be used to persistently retry to
    connect if the websockets connection drops.
    3. An awaitable connection that must be manually closed by the user.

    See below for examples of all three cases.

    Parameters
    ----------
    uri
        The uri to the RDDMS server. This should be the uri to a websockets
        endpoint to an ETP server.
    data_partition_id
        The data partition id used when connecting to the OSDU open-etp-server
        in multi-partition mode. Default is `""`.
    authorization
        Bearer token used for authenticating to the RDDMS server. This token
        should be on the form `"Bearer 1234..."`. Default is `""`.
    etp_timeout
        The timeout in seconds for when to stop waiting for a message from the
        server. Setting it to `None` will persist the connection indefinetly.
        Default is `None`.
    max_message_size
        The maximum number of bytes for a single websockets message. Default is
        `2**20` corresponding to `1` MiB.
    use_compression
        Flag to toggle if compression of the messages should be applied. So far
        the client (and the server) only supports compression with gzip.
        Default is `True` and compression is applied.


    Examples
    --------
    An example of connecting to an RDDMS server using
    [`rddms_connect`][rddms_io.client.rddms_connect] as a context manager is:

        async with rddms_connect(...) as rddms_client:
            ...

    In this case the closing message is sent and the websockets connection is
    closed once the program exits the context manager.


    To persist a connection if the websockets connection is dropped (for any
    reason), use :func:`rddms_connect` as an asynchronous generator, viz.:

        import websockets

        async for rddms_client in rddms_connect(...):
            try:
                ...
            except websockets.ConnectionClosed:
                continue

            # Include `break` to avoid re-running the whole block if the
            # iteration runs without any errors.
            break

    Note that in this case the whole program under the `try`-block is re-run
    from the start if the iteration completes normally, or if the websockets
    connection is dropped. Therefore, make sure to include a `break` at the end
    of the `try`-block (as in the example above).


    The third option is to set up a connection via `await` and then manually
    close the connection once done:

        rddms_client = await rddms_connect(...)
        ...
        await rddms_client.close()

    See Also
    --------
    [`pyetp.client.etp_connect`][pyetp.client.etp_connect]:
        The [`rddms_connect`][rddms_io.client.rddms_connect]-class is a thin
        wrapper around [`etp_connect`][pyetp.client.etp_connect].
    """

    def __init__(
        self,
        uri: str,
        data_partition_id: str = "",
        authorization: str | SecretStr = "",
        etp_timeout: float | None = None,
        max_message_size: int = 2**20,
        use_compression: bool = True,
    ) -> None:
        self.uri = uri
        self.data_partition_id = data_partition_id

        if isinstance(authorization, SecretStr):
            self.authorization = authorization
        else:
            self.authorization = SecretStr(authorization)

        self.etp_timeout = etp_timeout
        self.max_message_size = max_message_size
        self.use_compression = use_compression

    def __await__(self) -> typing.Generator[None, None, RDDMSClient]:
        return self.__aenter__().__await__()

    async def __aenter__(self) -> RDDMSClient:
        etp_client = await etp_connect(
            uri=self.uri,
            data_partition_id=self.data_partition_id,
            authorization=self.authorization,
            etp_timeout=self.etp_timeout,
            max_message_size=self.max_message_size,
            use_compression=self.use_compression,
        )
        self.rddms_client = RDDMSClient(etp_client)

        return self.rddms_client

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return await self.rddms_client.close()

    async def __aiter__(self) -> AsyncGenerator[RDDMSClient]:
        async for etp_client in etp_connect(
            uri=self.uri,
            data_partition_id=self.data_partition_id,
            authorization=self.authorization,
            etp_timeout=self.etp_timeout,
            max_message_size=self.max_message_size,
        ):
            yield RDDMSClient(etp_client)
